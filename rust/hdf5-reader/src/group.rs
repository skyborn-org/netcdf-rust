use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

/// Upper bound on symbol-table entries collected for one old-style group.
const MAX_OLD_GROUP_ENTRIES: usize = 1_048_576;

use crate::attribute_api::{
    collect_attribute_messages_storage, decoded_vlen_strings_storage, resolve_vlen_bytes_storage,
    Attribute,
};
use crate::btree_v1;
use crate::btree_v2;
use crate::checksum::jenkins_lookup3;
use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::fractal_heap::{FractalHeap, FractalHeapDirectBlockCache};
use crate::io::Cursor;
use crate::local_heap::LocalHeap;
use crate::messages::datatype::VarLenKind;
use crate::messages::link::{self, LinkMessage, LinkTarget};
use crate::messages::link_info::LinkInfoMessage;
use crate::messages::symbol_table_msg::SymbolTableMessage;
use crate::messages::HdfMessage;
use crate::storage::Storage;
use crate::FileContext;

/// A group within an HDF5 file.
#[derive(Clone)]
pub struct Group {
    context: Arc<FileContext>,
    pub(crate) name: String,
    pub(crate) address: u64,
    /// Address of the root group's object header, used for resolving soft links.
    pub(crate) root_address: u64,
    depth: usize,
    _header_lease: Option<Arc<crate::header_cache::HeaderLease>>,
}

/// Target of a symbol table entry in an old-style group.
#[derive(Debug)]
enum OldStyleTarget {
    /// Object header address.
    Hard(u64),
    /// Soft link value (symbol table entry cache type 2).
    Soft(String),
}

/// Names and targets of an old-style group, cached per group address.
pub(crate) struct OldGroupEntries {
    entries: Vec<(String, OldStyleTarget)>,
    names: std::collections::HashMap<String, usize>,
}
#[derive(Clone)]
struct ChildEntry {
    name: String,
    location: ObjectLocation,
    /// The link's stored creation order, when its group tracks it.
    creation_order: Option<u64>,
}

impl ChildEntry {
    /// Links with the same identity are one child, whichever storage holds them.
    fn identity(&self) -> (String, u64, *const FileContext) {
        (
            self.name.clone(),
            self.location.address,
            Arc::as_ptr(&self.location.context),
        )
    }
}

#[derive(Clone)]
struct ObjectLocation {
    context: Arc<FileContext>,
    address: u64,
    root_address: u64,
}

/// State for one top-level link resolution.
///
/// The depth is the number of soft or external links being expanded on the
/// current stack, including links met while resolving the intermediate
/// components of another link's target path, so `/s -> "/s/x"` cannot restart
/// the count. `active` rejects a link that is re-entered while it is still being
/// expanded, and `expansions` bounds the total work of one top-level link so
/// that non-cyclic link fan-out cannot grow exponentially.
#[derive(Default)]
struct LinkWalk {
    active: RefCell<Vec<(usize, u64, String)>>,
    expansions: Cell<u32>,
    external_depth: Cell<usize>,
}

impl LinkWalk {
    /// Maximum nesting depth of soft and external links.
    const MAX_DEPTH: u32 = 16;
    /// Maximum number of link expansions in one top-level resolution.
    const MAX_EXPANSIONS: u32 = 1024;

    fn enter(&self, file: usize, base: u64, target: &str, link_kind: &str) -> Result<()> {
        let mut active = self.active.borrow_mut();
        if active.len() as u32 >= Self::MAX_DEPTH {
            return Err(Error::ResourceLimit(format!(
                "{} resolution exceeded maximum depth ({}) — possible cycle at '{}'",
                link_kind,
                Self::MAX_DEPTH,
                target,
            )));
        }
        if active
            .iter()
            .any(|(f, b, t)| *f == file && *b == base && t == target)
        {
            return Err(Error::Other(format!(
                "{} cycle detected at '{}'",
                link_kind, target
            )));
        }
        // A listing resolves each child link as its own top-level resolution.
        if active.is_empty() {
            self.expansions.set(0);
        }
        let expansions = self.expansions.get() + 1;
        if expansions > Self::MAX_EXPANSIONS {
            return Err(Error::ResourceLimit(format!(
                "{} resolution exceeded maximum expansions ({}) at '{}'",
                link_kind,
                Self::MAX_EXPANSIONS,
                target,
            )));
        }
        self.expansions.set(expansions);
        active.push((file, base, target.to_string()));
        Ok(())
    }

    fn leave(&self) {
        self.active.borrow_mut().pop();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChildObjectKind {
    Group,
    Dataset,
    CommittedDatatype,
    Other,
}

enum SoftLinkOutcome {
    Resolved(ObjectLocation),
    Dangling,
    CycleOrLimit(Error),
}

fn is_link_limit_error(err: &Error) -> bool {
    matches!(err, Error::Other(msg) if msg.contains("cycle detected"))
        || matches!(err, Error::ResourceLimit(msg) if msg.contains("exceeded maximum depth")
            || msg.contains("exceeded maximum expansions"))
}

fn is_dangling_link_error(err: &Error) -> bool {
    matches!(err, Error::GroupNotFound(_) | Error::DatasetNotFound(_))
        || matches!(err, Error::Other(msg) if msg.contains("target '") && msg.ends_with("' not found"))
}

impl Group {
    /// Create a group from a known object header address.
    pub(crate) fn new(
        context: Arc<FileContext>,
        address: u64,
        name: String,
        root_address: u64,
        depth: usize,
    ) -> Self {
        let header_lease = context.header_cache.lease(address);
        Group {
            context,
            name,
            address,
            root_address,
            depth,
            _header_lease: header_lease,
        }
    }

    fn open_child_group(&self, child: &ChildEntry) -> Result<Group> {
        let next_depth = self
            .depth
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("group depth overflow".into()))?;
        if next_depth > self.context.security_limits.max_group_depth {
            return Err(Error::ResourceLimit(format!(
                "group depth {next_depth} exceeds max_group_depth ({})",
                self.context.security_limits.max_group_depth
            )));
        }
        self.context
            .security_state
            .try_record_group(&self.context.security_limits)
            .map_err(Error::ResourceLimit)?;
        Ok(Group::new(
            child.location.context.clone(),
            child.location.address,
            child.name.clone(),
            child.location.root_address,
            next_depth,
        ))
    }

    /// Group name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Object header address of this group within the file.
    pub fn address(&self) -> u64 {
        self.address
    }

    /// Materialize the full file backing this group.
    pub fn file_data(&self) -> Result<crate::storage::StorageBuffer> {
        self.context.full_file_data()
    }

    /// Access the underlying random-access storage backend.
    pub fn storage(&self) -> &dyn Storage {
        self.context.storage.as_ref()
    }

    /// Size of file offsets in bytes.
    pub fn offset_size(&self) -> u8 {
        self.context.superblock.offset_size
    }

    /// Size of file lengths in bytes.
    pub fn length_size(&self) -> u8 {
        self.context.superblock.length_size
    }

    /// Resolve a file-local variable-length attribute reference. The payload
    /// contains the declared element count times `base_element_size` bytes.
    pub fn resolve_vlen_reference_bytes(
        &self,
        reference: &[u8],
        base_element_size: usize,
    ) -> Result<Vec<u8>> {
        self.context
            .resolve_vlen_reference_bytes(reference, base_element_size)
    }

    /// Parse (or retrieve from cache) the object header at the given address.
    fn cached_header(&self, addr: u64) -> Result<Arc<crate::object_header::ObjectHeader>> {
        self.context.get_or_parse_header(addr)
    }

    fn local_location(&self, address: u64) -> ObjectLocation {
        ObjectLocation {
            context: self.context.clone(),
            address,
            root_address: self.root_address,
        }
    }

    /// Return all named (committed) HDF5 datatypes linked directly into this group.
    pub fn committed_datatypes(
        &self,
    ) -> Result<Vec<(String, crate::messages::datatype::Datatype)>> {
        let mut out = Vec::new();
        for child in self.resolve_children()? {
            let header = self
                .cached_child_header(&child)
                .map_err(|err| err.with_context(self.child_context(&child)))?;
            if classify_child_header(header.as_ref()) != ChildObjectKind::CommittedDatatype {
                continue;
            }
            for msg in &header.messages {
                if let HdfMessage::Datatype(dt_msg) = msg {
                    out.push((child.name, dt_msg.datatype.clone()));
                    break;
                }
            }
        }
        Ok(out)
    }

    /// List all child groups.
    pub fn groups(&self) -> Result<Vec<Group>> {
        let (groups, _) = self.resolve_member_objects()?;
        Ok(groups)
    }

    /// List all child members, partitioned into groups and datasets.
    pub fn members(&self) -> Result<(Vec<Group>, Vec<Dataset>)> {
        self.resolve_member_objects()
    }

    /// List all child members partitioned into groups, datasets, and committed datatypes
    /// in a single pass over the group's links without extra header lookups.
    #[expect(
        clippy::type_complexity,
        reason = "returns partitioned groups, datasets, and named committed datatypes in one pass"
    )]
    pub fn members_and_committed_datatypes(
        &self,
    ) -> Result<(
        Vec<Group>,
        Vec<Dataset>,
        Vec<(String, crate::messages::datatype::Datatype)>,
    )> {
        self.resolve_member_objects_impl(true)
    }

    fn resolve_member_objects(&self) -> Result<(Vec<Group>, Vec<Dataset>)> {
        let (groups, datasets, _) = self.resolve_member_objects_impl(false)?;
        Ok((groups, datasets))
    }

    #[expect(
        clippy::type_complexity,
        reason = "internal single-pass partition of groups, datasets, and optional committed datatypes"
    )]
    fn resolve_member_objects_impl(
        &self,
        collect_committed: bool,
    ) -> Result<(
        Vec<Group>,
        Vec<Dataset>,
        Vec<(String, crate::messages::datatype::Datatype)>,
    )> {
        let children = self.resolve_children()?;
        let mut groups = Vec::new();
        let mut datasets = Vec::new();
        let mut committed = Vec::new();
        for child in &children {
            self.context
                .security_state
                .try_record_visited_object(&self.context.security_limits)
                .map_err(Error::ResourceLimit)?;
            let header = self
                .cached_child_header(child)
                .map_err(|err| err.with_context(self.child_context(child)))?;
            match classify_child_header(header.as_ref()) {
                ChildObjectKind::Group => {
                    groups.push(self.open_child_group(child)?);
                }
                ChildObjectKind::Dataset => {
                    if let Some(dataset) = self.try_open_child_dataset(child)? {
                        datasets.push(dataset);
                    }
                }
                ChildObjectKind::CommittedDatatype => {
                    if collect_committed {
                        for msg in &header.messages {
                            if let HdfMessage::Datatype(dt_msg) = msg {
                                committed.push((child.name.clone(), dt_msg.datatype.clone()));
                                break;
                            }
                        }
                    }
                }
                ChildObjectKind::Other => {}
            }
        }
        Ok((groups, datasets, committed))
    }

    /// Names of all child links in listing order without parsing child object
    /// headers or opening datasets. Useful when scanning wide groups.
    pub fn child_names(&self) -> Result<Vec<String>> {
        Ok(self
            .resolve_children()?
            .into_iter()
            .map(|child| child.name)
            .collect())
    }

    /// Names of the child groups and child datasets, in listing order,
    /// without opening the datasets or reading their attributes. Cheaper than
    /// [`Group::members`] when only the names are needed.
    pub fn member_names(&self) -> Result<(Vec<String>, Vec<String>)> {
        let mut groups = Vec::new();
        let mut datasets = Vec::new();
        for child in self.resolve_children()? {
            match self.child_object_kind(&child)? {
                ChildObjectKind::Group => groups.push(child.name),
                ChildObjectKind::Dataset => datasets.push(child.name),
                ChildObjectKind::CommittedDatatype | ChildObjectKind::Other => {}
            }
        }
        Ok((groups, datasets))
    }

    /// Get a child group by name.
    pub fn group(&self, name: &str) -> Result<Group> {
        self.group_in_walk(name, &LinkWalk::default())
    }

    fn group_in_walk(&self, name: &str, walk: &LinkWalk) -> Result<Group> {
        if let Some(child) = self.resolve_child_with_link_depth(name, walk)? {
            return match self.child_object_kind(&child)? {
                ChildObjectKind::Group => self.open_child_group(&child),
                ChildObjectKind::Dataset => Err(Error::GroupNotFound(format!(
                    "'{}' is a dataset, not a group",
                    name
                ))),
                ChildObjectKind::CommittedDatatype | ChildObjectKind::Other => {
                    Err(Error::GroupNotFound(format!("'{}' is not a group", name)))
                }
            };
        }
        Err(Error::GroupNotFound(name.to_string()))
    }

    /// List all child datasets.
    pub fn datasets(&self) -> Result<Vec<Dataset>> {
        let (_, datasets) = self.resolve_member_objects()?;
        Ok(datasets)
    }

    /// Get a child dataset by name.
    pub fn dataset(&self, name: &str) -> Result<Dataset> {
        if let Some(child) = self.resolve_child(name)? {
            if let Some(dataset) = self.try_open_child_dataset(&child)? {
                return Ok(dataset);
            }
            return Err(Error::DatasetNotFound(name.to_string()));
        }
        Err(Error::DatasetNotFound(name.to_string()))
    }

    /// The group's attributes as stored, each with the exact bytes of its
    /// datatype (see [`crate::RawAttribute`]). Values are not decoded; the
    /// object header is parsed again for each call.
    pub fn raw_attributes(&self) -> Result<Vec<crate::RawAttribute>> {
        crate::attribute_api::collect_raw_attributes(&self.context, self.address)
    }

    /// List attributes on this group.
    pub fn attributes(&self) -> Result<Vec<Attribute>> {
        // `cached_header` already resolves shared messages, including those
        // stored in the shared object header message (SOHM) table, so the
        // group attribute path supports the same sharing the dataset path does.
        let header = self.cached_header(self.address)?;
        collect_attribute_messages_storage(
            &header,
            self.context.storage.as_ref(),
            self.offset_size(),
            self.length_size(),
            Some(self.context.filter_registry.as_ref()),
            self.context.security_limits.max_attrs_per_object,
            self.context.max_object_header_bytes,
            Some((
                &self.context.security_limits,
                self.context.security_state.as_ref(),
            )),
            |heap_id, msg_type| self.context.resolve_sohm_message(heap_id, msg_type),
        )?
        .into_iter()
        .map(|attr| {
            let element_count = attr.dataspace.num_elements().ok();
            let decoded_strings = element_count.and_then(|element_count| {
                decoded_vlen_strings_storage(
                    &attr.datatype,
                    &attr.raw_data,
                    self.context.as_ref(),
                    element_count,
                )
            });
            let raw_data = match &attr.datatype {
                crate::messages::datatype::Datatype::VarLen {
                    base,
                    kind: VarLenKind::String,
                    ..
                } if base.is_vlen_string_base()
                    && matches!(attr.dataspace.num_elements(), Ok(1)) =>
                {
                    match resolve_vlen_bytes_storage(&attr.raw_data, self.context.as_ref()) {
                        Ok(bytes) => bytes,
                        Err(err @ Error::ResourceLimit(_)) => return Err(err),
                        Err(_) => attr.raw_data.clone(),
                    }
                }
                _ => attr.raw_data.clone(),
            };
            Ok(Attribute {
                name: attr.name,
                datatype: attr.datatype,
                shape: match attr.dataspace.dataspace_type {
                    crate::messages::dataspace::DataspaceType::Scalar => vec![],
                    crate::messages::dataspace::DataspaceType::Null => vec![0],
                    crate::messages::dataspace::DataspaceType::Simple => attr.dataspace.dims,
                },
                raw_data,
                decoded_strings,
            })
        })
        .collect::<Result<Vec<_>>>()
    }

    /// Check whether this group defines an attribute named `name` without
    /// decoding attribute payloads or allocating a full `Vec<Attribute>`.
    ///
    /// Inspects compact header messages first, falling back to dense storage
    /// only when an `AttributeInfo` message is present.
    pub fn has_attribute(&self, name: &str) -> Result<bool> {
        let header = self.cached_header(self.address)?;
        crate::attribute_api::has_attribute_storage(
            &header,
            name,
            self.context.storage.as_ref(),
            self.offset_size(),
            self.length_size(),
            Some(self.context.filter_registry.as_ref()),
            self.context.security_limits.max_attrs_per_object,
            Some((
                &self.context.security_limits,
                self.context.security_state.as_ref(),
            )),
        )
    }

    /// Find an attribute by name.
    pub fn attribute(&self, name: &str) -> Result<Attribute> {
        let attrs = self.attributes()?;
        attrs
            .into_iter()
            .find(|a| a.name == name)
            .ok_or_else(|| Error::AttributeNotFound(name.to_string()))
    }

    /// Resolve children from the object header.
    /// Handles both old-style (symbol table) and new-style (link messages) groups.
    fn resolve_children(&self) -> Result<Vec<ChildEntry>> {
        self.resolve_children_with_link_depth(&LinkWalk::default())
    }

    fn resolve_child(&self, name: &str) -> Result<Option<ChildEntry>> {
        self.resolve_child_with_link_depth(name, &LinkWalk::default())
    }

    fn resolve_child_with_link_depth(
        &self,
        name: &str,
        walk: &LinkWalk,
    ) -> Result<Option<ChildEntry>> {
        let header = self.cached_header(self.address)?;

        let mut link_info: Option<LinkInfoMessage> = None;
        let mut matching_compact_link: Option<LinkMessage> = None;

        for msg in &header.messages {
            match msg {
                HdfMessage::SymbolTable(st) => {
                    let entries = self.old_group_entries(st)?;
                    let Some((entry_name, target)) = entries
                        .names
                        .get(name)
                        .and_then(|&idx| entries.entries.get(idx))
                    else {
                        return Ok(None);
                    };
                    return self.resolve_old_style_target(entry_name.clone(), target, walk, false);
                }
                HdfMessage::Link(link) if link.name == name => {
                    matching_compact_link = Some(link.clone());
                }
                HdfMessage::LinkInfo(li) => {
                    link_info = Some(li.clone());
                }
                _ => {}
            }
        }

        if let Some(link) = matching_compact_link {
            if let Some(child) = self.resolve_link_message_target(&link, walk, false)? {
                return Ok(Some(child));
            }
        }

        if let Some(ref li) = link_info {
            if !Cursor::is_undefined_offset(li.fractal_heap_address, self.offset_size()) {
                return self.resolve_dense_link_storage(li, name, walk);
            }
        }

        Ok(None)
    }

    /// Return raw link messages stored directly in this group without following targets.
    ///
    /// Includes hard, soft (including dangling), and external links from compact,
    /// dense, or legacy symbol-table group storage.
    pub fn raw_links(&self) -> Result<Vec<LinkMessage>> {
        let header = self.cached_header(self.address)?;
        let mut link_info: Option<LinkInfoMessage> = None;
        let mut links: Vec<LinkMessage> = Vec::new();

        for msg in &header.messages {
            match msg {
                HdfMessage::SymbolTable(st) => {
                    let entries = self.old_group_entries(st)?;
                    return Ok(entries
                        .entries
                        .iter()
                        .map(|(name, target)| LinkMessage {
                            name: name.clone(),
                            creation_order: None,
                            target: match target {
                                OldStyleTarget::Hard(address) => {
                                    LinkTarget::Hard { address: *address }
                                }
                                OldStyleTarget::Soft(path) => {
                                    LinkTarget::Soft { path: path.clone() }
                                }
                            },
                        })
                        .collect());
                }
                HdfMessage::Link(link) => links.push(link.clone()),
                HdfMessage::LinkInfo(li) => link_info = Some(li.clone()),
                _ => {}
            }
        }

        if let Some(ref li) = link_info {
            if !Cursor::is_undefined_offset(li.fractal_heap_address, self.offset_size()) {
                let mut seen: HashSet<String> = links.iter().map(|l| l.name.clone()).collect();
                for link in self.collect_dense_links_storage(li)? {
                    if seen.insert(link.name.clone()) {
                        links.push(link);
                    }
                }
            }
        }
        Ok(links)
    }

    /// Resolve children with a shared link walk to prevent cycles.
    fn resolve_children_with_link_depth(&self, walk: &LinkWalk) -> Result<Vec<ChildEntry>> {
        let header = self.cached_header(self.address)?;

        let mut children = Vec::new();

        // Check for old-style groups (symbol table message)
        let mut found_symbol_table = false;
        // Check for new-style groups (link messages)
        let mut link_info: Option<LinkInfoMessage> = None;
        let mut links: Vec<LinkMessage> = Vec::new();

        for msg in &header.messages {
            match msg {
                HdfMessage::SymbolTable(st) => {
                    found_symbol_table = true;
                    let entries = self.old_group_entries(st)?;
                    children.clear();
                    for (name, target) in &entries.entries {
                        if let Some(child) =
                            self.resolve_old_style_target(name.clone(), target, walk, true)?
                        {
                            children.push(child);
                        }
                    }
                }
                HdfMessage::Link(link) => {
                    links.push(link.clone());
                }
                HdfMessage::LinkInfo(li) => {
                    link_info = Some(li.clone());
                }
                _ => {}
            }
        }

        if !found_symbol_table {
            // New-style group: use compact links from header messages
            self.resolve_link_targets(&links, walk, &mut children)?;

            // Dense-link storage can coexist with compact links, so merge both.
            if let Some(ref li) = link_info {
                if !Cursor::is_undefined_offset(li.fractal_heap_address, self.offset_size()) {
                    let mut seen: HashSet<_> = children.iter().map(ChildEntry::identity).collect();
                    for child in self.resolve_dense_links_storage(li, walk)? {
                        if seen.insert(child.identity()) {
                            children.push(child);
                        }
                    }
                }
            }

            // Storage order is not creation order: libhdf5 places compact link
            // messages wherever the object header has room, and dense links
            // sit in name-hash order. When the group tracks creation order
            // (every link carries one, as in all NetCDF-4 groups), list the
            // children in it, as `H5Literate(H5_INDEX_CRT_ORDER)` and netcdf-c
            // do. A stable sort keeps any equal values in storage order.
            if children.iter().all(|child| child.creation_order.is_some()) {
                children.sort_by_key(|child| child.creation_order);
            }
        }

        Ok(children)
    }

    /// Resolve link targets (hard and soft), appending to `children`.
    fn resolve_link_targets(
        &self,
        links: &[LinkMessage],
        walk: &LinkWalk,
        children: &mut Vec<ChildEntry>,
    ) -> Result<()> {
        for link in links {
            if let Some(child) = self.resolve_link_message_target(link, walk, true)? {
                children.push(child);
            }
        }
        Ok(())
    }

    fn resolve_link_message_target(
        &self,
        link: &LinkMessage,
        walk: &LinkWalk,
        skip_cycles: bool,
    ) -> Result<Option<ChildEntry>> {
        match &link.target {
            LinkTarget::Hard { address } => Ok(Some(ChildEntry {
                name: link.name.clone(),
                location: self.local_location(*address),
                creation_order: link.creation_order,
            })),
            LinkTarget::Soft { path } => self.resolve_soft_child(
                link.name.clone(),
                path,
                walk,
                link.creation_order,
                skip_cycles,
            ),
            LinkTarget::External { filename, path } => Ok(self
                .resolve_external_link(filename, path, walk)?
                .map(|location| ChildEntry {
                    name: link.name.clone(),
                    location,
                    creation_order: link.creation_order,
                })),
        }
    }

    /// Resolve a symbol table entry. Dangling soft links are omitted; during
    /// enumeration cycle/depth errors are also omitted while I/O and corruption
    /// errors always propagate.
    fn resolve_old_style_target(
        &self,
        name: String,
        target: &OldStyleTarget,
        walk: &LinkWalk,
        skip_cycles: bool,
    ) -> Result<Option<ChildEntry>> {
        match target {
            OldStyleTarget::Hard(address) => Ok(Some(ChildEntry {
                name,
                location: self.local_location(*address),
                creation_order: None,
            })),
            OldStyleTarget::Soft(path) => {
                self.resolve_soft_child(name, path, walk, None, skip_cycles)
            }
        }
    }

    fn resolve_soft_child(
        &self,
        name: String,
        path: &str,
        walk: &LinkWalk,
        creation_order: Option<u64>,
        skip_cycles: bool,
    ) -> Result<Option<ChildEntry>> {
        match self.resolve_soft_link_outcome(path, walk)? {
            SoftLinkOutcome::Resolved(location) => Ok(Some(ChildEntry {
                name,
                location,
                creation_order,
            })),
            SoftLinkOutcome::Dangling => Ok(None),
            SoftLinkOutcome::CycleOrLimit(_) if skip_cycles => Ok(None),
            SoftLinkOutcome::CycleOrLimit(err) => Err(err),
        }
    }

    /// Read the group's entries without holding the file-wide cache lock.
    fn old_group_entries(&self, st: &SymbolTableMessage) -> Result<Arc<OldGroupEntries>> {
        if let Some(cached) = self.context.old_groups.lock().get(&self.address).cloned() {
            return Ok(cached);
        }

        let entries = self.read_old_style_group_storage(st)?;
        let mut names = std::collections::HashMap::new();
        for (idx, (name, _)) in entries.iter().enumerate() {
            names.entry(name.clone()).or_insert(idx);
        }
        let value = Arc::new(OldGroupEntries { entries, names });
        let mut cache = self.context.old_groups.lock();
        Ok(cache.entry(self.address).or_insert(value).clone())
    }

    /// Names and targets of the entries of an old-style group.
    fn read_old_style_group_storage(
        &self,
        st: &SymbolTableMessage,
    ) -> Result<Vec<(String, OldStyleTarget)>> {
        let heap = LocalHeap::parse_at_storage(
            self.context.storage.as_ref(),
            st.heap_address,
            self.offset_size(),
            self.length_size(),
        )?;

        let leaves = btree_v1::collect_btree_v1_leaves_storage_with_k(
            self.context.storage.as_ref(),
            st.btree_address,
            self.offset_size(),
            self.length_size(),
            None,
            &[],
            None,
            Some(self.context.superblock.group_internal_node_k),
        )?;

        let mut heap_bytes = None;
        let mut children = Vec::new();
        let mut visited_snods = HashSet::new();
        let mut snod_ranges = BTreeMap::new();
        let offset_size = usize::from(self.offset_size());
        let entry_size = offset_size
            .checked_mul(2)
            .and_then(|n| n.checked_add(4 + 4 + 16))
            .ok_or_else(|| Error::InvalidData("symbol table entry size overflows usize".into()))?;
        let header_len = 8usize
            .checked_add(offset_size.checked_mul(2).ok_or_else(|| {
                Error::InvalidData("symbol table node header size overflows usize".into())
            })?)
            .ok_or_else(|| {
                Error::InvalidData("symbol table node header size overflows usize".into())
            })?;
        for (_key, snod_address) in &leaves {
            if !visited_snods.insert(*snod_address) {
                return Err(Error::InvalidData(format!(
                    "old-style group revisits symbol table node at offset {snod_address:#x}"
                )));
            }
            let prefix = self
                .context
                .read_metadata_range(*snod_address, header_len)?;
            let mut prefix_cursor = Cursor::new(prefix.as_ref());
            let sig = prefix_cursor.read_bytes(4)?;
            if sig != *b"SNOD" {
                return Err(Error::InvalidData(format!(
                    "expected SNOD signature at offset {:#x}",
                    snod_address
                )));
            }
            let version = prefix_cursor.read_u8()?;
            if version != 1 {
                return Err(Error::InvalidData(format!(
                    "unsupported symbol table node version {}",
                    version
                )));
            }
            prefix_cursor.skip(1)?;
            let num_symbols = prefix_cursor.read_u16_le()?;
            let next_total = children
                .len()
                .checked_add(usize::from(num_symbols))
                .ok_or_else(|| {
                    Error::InvalidData("old-style group entry count overflows".into())
                })?;
            if next_total > MAX_OLD_GROUP_ENTRIES {
                return Err(Error::InvalidData(format!(
                    "old-style group exceeds entry limit {MAX_OLD_GROUP_ENTRIES}"
                )));
            }
            let node_len = 8usize
                .checked_add(
                    usize::from(num_symbols)
                        .checked_mul(entry_size)
                        .ok_or_else(|| {
                            Error::InvalidData("symbol table node size overflows usize".into())
                        })?,
                )
                .ok_or_else(|| {
                    Error::InvalidData("symbol table node size overflows usize".into())
                })?;
            crate::io::record_non_overlapping_range(
                &mut snod_ranges,
                *snod_address,
                node_len as u64,
                "symbol table node traversal",
            )?;
            let bytes = self.context.read_metadata_range(*snod_address, node_len)?;
            let mut cursor = Cursor::new(bytes.as_ref());
            let snod = crate::symbol_table::SymbolTableNode::parse(
                &mut cursor,
                self.offset_size(),
                self.length_size(),
            )?;

            for entry in &snod.entries {
                if heap_bytes.is_none() {
                    let len = usize::try_from(heap.data_segment_size)
                        .map_err(|_| Error::InvalidData("heap segment exceeds usize".into()))?;
                    crate::io::check_metadata_read_len(
                        len,
                        self.context.max_object_header_bytes,
                        Some((
                            &self.context.security_limits,
                            self.context.security_state.as_ref(),
                        )),
                        "local heap segment",
                    )?;
                    self.context
                        .security_state
                        .try_reserve_alloc(len, &self.context.security_limits)
                        .map_err(Error::ResourceLimit)?;
                    heap_bytes = Some(
                        self.context
                            .read_metadata_range(heap.data_segment_address, len)?,
                    );
                }
                let heap_segment = heap_bytes
                    .as_ref()
                    .ok_or_else(|| Error::InvalidData("local heap segment not loaded".into()))?
                    .as_ref();
                let name = heap.get_string_segment(entry.link_name_offset, heap_segment)?;
                let target = if entry.cache_type == 2 {
                    // A soft link: the scratch pad holds the local heap offset
                    // of the link value; the object header address is undefined.
                    let offset = u32::from_le_bytes([
                        entry.scratch[0],
                        entry.scratch[1],
                        entry.scratch[2],
                        entry.scratch[3],
                    ]);
                    OldStyleTarget::Soft(heap.get_string_segment(u64::from(offset), heap_segment)?)
                } else {
                    OldStyleTarget::Hard(entry.object_header_address)
                };
                children.push((name, target));
            }
        }

        Ok(children)
    }

    fn collect_dense_links_storage(&self, link_info: &LinkInfoMessage) -> Result<Vec<LinkMessage>> {
        let heap = FractalHeap::parse_at_storage(
            self.context.storage.as_ref(),
            link_info.fractal_heap_address,
            self.offset_size(),
            self.length_size(),
        )?;

        let btree_header = btree_v2::BTreeV2Header::parse_at_storage(
            self.context.storage.as_ref(),
            link_info.btree_name_index_address,
            self.offset_size(),
            self.length_size(),
        )?;

        let records = btree_v2::collect_btree_v2_records_storage(
            self.context.storage.as_ref(),
            &btree_header,
            self.offset_size(),
            self.length_size(),
            None,
            &[],
            None,
        )?;

        let mut links = Vec::new();
        let mut direct_block_cache = FractalHeapDirectBlockCache::default();
        for record in &records {
            let heap_id = match record {
                btree_v2::BTreeV2Record::LinkNameHash { heap_id, .. }
                | btree_v2::BTreeV2Record::CreationOrder { heap_id, .. } => heap_id,
                _ => continue,
            };

            let managed_bytes = heap.get_object_storage_cached_with_security(
                heap_id,
                self.context.storage.as_ref(),
                self.offset_size(),
                self.length_size(),
                &mut direct_block_cache,
                Some(self.context.filter_registry.as_ref()),
                Some((
                    &self.context.security_limits,
                    self.context.security_state.as_ref(),
                )),
            )?;

            let mut link_cursor = Cursor::new(&managed_bytes);
            let link_msg = link::parse(
                &mut link_cursor,
                self.offset_size(),
                self.length_size(),
                managed_bytes.len(),
            )?;
            links.push(link_msg);
        }

        Ok(links)
    }

    fn resolve_dense_links_storage(
        &self,
        link_info: &LinkInfoMessage,
        walk: &LinkWalk,
    ) -> Result<Vec<ChildEntry>> {
        let mut children = Vec::new();
        for link_msg in self.collect_dense_links_storage(link_info)? {
            if let Some(child) = self.resolve_link_message_target(&link_msg, walk, true)? {
                children.push(child);
            }
        }
        Ok(children)
    }

    fn resolve_dense_link_storage(
        &self,
        link_info: &LinkInfoMessage,
        name: &str,
        walk: &LinkWalk,
    ) -> Result<Option<ChildEntry>> {
        let heap = FractalHeap::parse_at_storage(
            self.context.storage.as_ref(),
            link_info.fractal_heap_address,
            self.offset_size(),
            self.length_size(),
        )?;

        let btree_header = btree_v2::BTreeV2Header::parse_at_storage(
            self.context.storage.as_ref(),
            link_info.btree_name_index_address,
            self.offset_size(),
            self.length_size(),
        )?;

        let records = btree_v2::collect_btree_v2_link_name_hash_records_storage(
            self.context.storage.as_ref(),
            &btree_header,
            self.offset_size(),
            self.length_size(),
            jenkins_lookup3(name.as_bytes()),
        )?;

        let mut direct_block_cache = FractalHeapDirectBlockCache::default();
        for record in &records {
            let btree_v2::BTreeV2Record::LinkNameHash { heap_id, .. } = record else {
                continue;
            };

            let managed_bytes = heap.get_object_storage_cached_with_security(
                heap_id,
                self.context.storage.as_ref(),
                self.offset_size(),
                self.length_size(),
                &mut direct_block_cache,
                Some(self.context.filter_registry.as_ref()),
                Some((
                    &self.context.security_limits,
                    self.context.security_state.as_ref(),
                )),
            )?;

            let mut link_cursor = Cursor::new(&managed_bytes);
            let link_msg = link::parse(
                &mut link_cursor,
                self.offset_size(),
                self.length_size(),
                managed_bytes.len(),
            )?;
            if link_msg.name == name {
                return self.resolve_link_message_target(&link_msg, walk, false);
            }
        }

        Ok(None)
    }

    pub fn child_name_by_address(&self, address: u64) -> Result<Option<String>> {
        Ok(self
            .resolve_children()?
            .into_iter()
            .find(|child| child.location.address == address)
            .map(|child| child.name))
    }

    fn child_context(&self, child: &ChildEntry) -> String {
        format!("child '{}' at {:#x}", child.name, child.location.address)
    }

    fn child_object_kind(&self, child: &ChildEntry) -> Result<ChildObjectKind> {
        self.context
            .security_state
            .try_record_visited_object(&self.context.security_limits)
            .map_err(Error::ResourceLimit)?;
        let header = self
            .cached_child_header(child)
            .map_err(|err| err.with_context(self.child_context(child)))?;

        Ok(classify_child_header(header.as_ref()))
    }

    fn try_open_child_dataset(&self, child: &ChildEntry) -> Result<Option<Dataset>> {
        let header = self
            .cached_child_header(child)
            .map_err(|err| err.with_context(self.child_context(child)))?;

        if classify_child_header(header.as_ref()) != ChildObjectKind::Dataset {
            return Ok(None);
        }

        let context = &child.location.context;
        let cached = context
            .dataset_object_cache
            .lock()
            .get(&child.location.address)
            .cloned();
        if let Some(template) = cached {
            let mut dataset = Dataset::from_template(context.clone(), template);
            // An object's metadata is shared, while each link retains its own name.
            dataset.name = child.name.clone();
            return Ok(Some(dataset));
        }

        // Parse outside the cache lock: dense attributes perform storage
        // reads, which can call back into user-provided storage backends.
        let dataset = Dataset::from_parsed_header(
            crate::dataset::DatasetParseContext {
                context: context.clone(),
            },
            child.location.address,
            child.name.clone(),
            header.as_ref(),
        )
        .map_err(|err| err.with_context(self.child_context(child)))?;
        context
            .dataset_object_cache
            .lock()
            .entry(child.location.address)
            .or_insert_with(|| dataset.template());
        Ok(Some(dataset))
    }

    fn cached_child_header(
        &self,
        child: &ChildEntry,
    ) -> Result<Arc<crate::object_header::ObjectHeader>> {
        child
            .location
            .context
            .get_or_parse_header(child.location.address)
    }

    fn resolve_soft_link_outcome(&self, path: &str, walk: &LinkWalk) -> Result<SoftLinkOutcome> {
        let base = if path.starts_with('/') {
            self.root_address
        } else {
            self.address
        };
        if let Err(err) = walk.enter(Arc::as_ptr(&self.context) as usize, base, path, "soft link") {
            return if is_link_limit_error(&err) {
                Ok(SoftLinkOutcome::CycleOrLimit(err))
            } else {
                Err(err)
            };
        }
        let location = self.resolve_path_location(path, walk, "soft link");
        walk.leave();
        match location {
            Ok(loc) => Ok(SoftLinkOutcome::Resolved(loc)),
            Err(err) if is_link_limit_error(&err) => Ok(SoftLinkOutcome::CycleOrLimit(err)),
            Err(err) if is_dangling_link_error(&err) => Ok(SoftLinkOutcome::Dangling),
            Err(err) => Err(err),
        }
    }

    fn resolve_external_link(
        &self,
        filename: &str,
        path: &str,
        walk: &LinkWalk,
    ) -> Result<Option<ObjectLocation>> {
        if self.context.external_link_resolver.is_none() {
            return Ok(None);
        }
        let ext_depth = walk.external_depth.get();
        let max_ext_depth = self.context.security_limits.max_external_link_depth;
        if ext_depth >= max_ext_depth {
            return Err(Error::ResourceLimit(format!(
                "external link depth {} exceeds max_external_link_depth ({max_ext_depth}) at '{filename}:{path}'",
                ext_depth.saturating_add(1),
            )));
        }
        walk.enter(
            Arc::as_ptr(&self.context) as usize,
            self.address,
            &format!("{filename}:{path}"),
            "external link",
        )?;
        walk.external_depth.set(ext_depth.saturating_add(1));
        let location = self
            .context
            .resolve_external_link_file(filename)
            .and_then(|file| {
                let Some(file) = file else {
                    return Ok(None);
                };
                let root = file.root_group()?;
                root.resolve_path_location(path, walk, "external link")
                    .map(Some)
            });
        walk.external_depth.set(ext_depth);
        walk.leave();
        location
    }

    fn resolve_path_location(
        &self,
        path: &str,
        walk: &LinkWalk,
        link_kind: &str,
    ) -> Result<ObjectLocation> {
        let parts: Vec<&str> = path
            .trim_matches('/')
            .split('/')
            .filter(|s| !s.is_empty())
            .collect();

        if parts.is_empty() {
            return Ok(self.local_location(self.root_address));
        }

        let start_addr = if path.starts_with('/') {
            self.root_address
        } else {
            self.address
        };

        let mut current_group = Group::new(
            self.context.clone(),
            start_addr,
            String::new(),
            self.root_address,
            self.depth,
        );

        // Intermediate components share the walk, so links met here count
        // towards the same depth and cycle guard as the link being resolved.
        for &part in &parts[..parts.len() - 1] {
            current_group = current_group.group_in_walk(part, walk)?;
        }

        let target_name = parts[parts.len() - 1];
        if let Some(child) = current_group.resolve_child_with_link_depth(target_name, walk)? {
            return Ok(child.location);
        }

        Err(Error::Other(format!(
            "{} target '{}' not found",
            link_kind, path
        )))
    }
}

fn classify_child_header(header: &crate::object_header::ObjectHeader) -> ChildObjectKind {
    let mut has_dataset_message = false;
    let mut has_attribute_message = false;
    let mut has_datatype_message = false;

    for msg in &header.messages {
        match msg {
            HdfMessage::SymbolTable(_)
            | HdfMessage::Link(_)
            | HdfMessage::LinkInfo(_)
            | HdfMessage::GroupInfo(_) => return ChildObjectKind::Group,
            HdfMessage::Attribute(_) | HdfMessage::AttributeInfo(_) => {
                has_attribute_message = true;
            }
            HdfMessage::Datatype(_) => {
                has_datatype_message = true;
            }
            HdfMessage::Dataspace(_)
            | HdfMessage::DataLayout(_)
            | HdfMessage::FillValue(_)
            | HdfMessage::FilterPipeline(_) => has_dataset_message = true,
            _ => {}
        }
    }

    if has_dataset_message {
        ChildObjectKind::Dataset
    } else if has_datatype_message {
        ChildObjectKind::CommittedDatatype
    } else if has_attribute_message {
        ChildObjectKind::Group
    } else {
        ChildObjectKind::Other
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExternalLinkResolver, Hdf5File, OpenOptions};

    const DENSE_GROUP: &[u8] = include_bytes!("../../../testdata/hdf5/dense_groups.h5");

    #[test]
    fn compact_and_dense_links_deduplicate_targets_and_preserve_aliases() {
        let file = Hdf5File::from_bytes(DENSE_GROUP).unwrap();
        let root = file.root_group().unwrap();
        let expected = root.resolve_children().unwrap();
        let original = &expected[0];
        let mut header = (*root.cached_header(root.address).unwrap()).clone();
        for name in [original.name.clone(), "alias".to_string()] {
            header.messages.push(HdfMessage::Link(LinkMessage {
                name,
                target: LinkTarget::Hard {
                    address: original.location.address,
                },
                creation_order: None,
            }));
        }
        root.context
            .header_cache
            .insert(root.address, Arc::new(header));

        let children = root.resolve_children().unwrap();
        assert_eq!(children.len(), expected.len() + 1);
        assert_eq!(children[0].name, original.name);
        assert_eq!(children[1].name, "alias");
        assert_eq!(children[0].location.address, children[1].location.address);
        let remaining: Vec<_> = children[2..].iter().map(|child| &child.name).collect();
        let expected: Vec<_> = expected[1..].iter().map(|child| &child.name).collect();
        assert_eq!(remaining, expected);
    }

    #[test]
    fn links_to_the_same_address_in_different_files_remain_distinct() {
        struct Resolver(Hdf5File);
        impl ExternalLinkResolver for Resolver {
            fn resolve_external_link(&self, _: &str) -> Result<Option<Hdf5File>> {
                Ok(Some(self.0.clone()))
            }
        }
        let external = Hdf5File::from_bytes(DENSE_GROUP).unwrap();
        let file = Hdf5File::from_bytes_with_options(
            DENSE_GROUP,
            OpenOptions::default().with_external_link_resolver(Arc::new(Resolver(external))),
        )
        .unwrap();
        let root = file.root_group().unwrap();
        let expected = root.resolve_children().unwrap();
        let original = &expected[0];
        let mut header = (*root.cached_header(root.address).unwrap()).clone();
        header.messages.push(HdfMessage::Link(LinkMessage {
            name: original.name.clone(),
            target: LinkTarget::External {
                filename: "external.h5".into(),
                path: format!("/{}", original.name),
            },
            creation_order: None,
        }));
        root.context
            .header_cache
            .insert(root.address, Arc::new(header));

        let children = root.resolve_children().unwrap();
        assert_eq!(children.len(), expected.len() + 1);
        assert_eq!(children[0].name, original.name);
        assert_eq!(children[1].name, original.name);
        assert_eq!(children[0].location.address, children[1].location.address);
        assert!(!Arc::ptr_eq(
            &children[0].location.context,
            &children[1].location.context
        ));
    }

    #[test]
    fn old_style_group_rejects_repeated_symbol_table_node() {
        let mut data = vec![0u8; 512];
        // Local heap at offset 64 (size 32, free offset 32, data segment at 128).
        data[64..68].copy_from_slice(b"HEAP");
        data[68] = 0;
        data[72..80].copy_from_slice(&32u64.to_le_bytes());
        data[80..88].copy_from_slice(&8u64.to_le_bytes());
        data[88..96].copy_from_slice(&128u64.to_le_bytes());
        data[128..131].copy_from_slice(b"a\0\0");

        // B-tree v1 leaf (type 0, level 0, 2 entries) at offset 200 both pointing to SNOD 320.
        let mut tree = Vec::new();
        tree.extend_from_slice(b"TREE");
        tree.push(0);
        tree.push(0);
        tree.extend_from_slice(&2u16.to_le_bytes());
        tree.extend_from_slice(&u64::MAX.to_le_bytes());
        tree.extend_from_slice(&u64::MAX.to_le_bytes());
        tree.extend_from_slice(&0u64.to_le_bytes());
        tree.extend_from_slice(&320u64.to_le_bytes());
        tree.extend_from_slice(&1u64.to_le_bytes());
        tree.extend_from_slice(&320u64.to_le_bytes());
        tree.extend_from_slice(&2u64.to_le_bytes());
        data[200..200 + tree.len()].copy_from_slice(&tree);

        // Minimal SNOD with 1 symbol entry at offset 320.
        data[320..324].copy_from_slice(b"SNOD");
        data[324] = 1;
        data[326..328].copy_from_slice(&1u16.to_le_bytes());

        // Minimal v2 superblock with 8-byte offsets/lengths pointing to a dummy root header at 400.
        let mut sb = Vec::new();
        sb.extend_from_slice(&crate::superblock::HDF5_MAGIC);
        sb.push(2);
        sb.push(8);
        sb.push(8);
        sb.push(0);
        sb.extend_from_slice(&0u64.to_le_bytes());
        sb.extend_from_slice(&u64::MAX.to_le_bytes());
        sb.extend_from_slice(&(data.len() as u64).to_le_bytes());
        sb.extend_from_slice(&400u64.to_le_bytes());
        let csum = jenkins_lookup3(&sb);
        sb.extend_from_slice(&csum.to_le_bytes());
        data[..sb.len()].copy_from_slice(&sb);

        let mut ohdr = Vec::new();
        ohdr.extend_from_slice(b"OHDR");
        ohdr.push(2);
        ohdr.push(0);
        ohdr.push(0);
        let csum = jenkins_lookup3(&ohdr);
        ohdr.extend_from_slice(&csum.to_le_bytes());
        data[400..400 + ohdr.len()].copy_from_slice(&ohdr);

        let file = Hdf5File::from_vec(data).unwrap();
        let group = file.root_group().unwrap();
        let st = SymbolTableMessage {
            btree_address: 200,
            heap_address: 64,
        };
        let err = group.read_old_style_group_storage(&st).unwrap_err();
        assert!(err.to_string().contains("revisits symbol table node"));
    }

    #[test]
    fn child_names_lists_links_without_parsing_child_headers() {
        let file = Hdf5File::from_bytes(DENSE_GROUP).unwrap();
        let root = file.root_group().unwrap();
        let names = root.child_names().unwrap();
        assert!(!names.is_empty());
        // Only the root group's header should have been parsed.
        assert_eq!(file.context.header_cache.len(), 1);
    }

    #[test]
    fn has_attribute_matches_attributes_for_compact_and_dense_storage() {
        let dense_bytes: &[u8] = include_bytes!("../../../testdata/hdf5/dense_huge_attribute.h5");
        let compact_bytes: &[u8] = include_bytes!("../../../testdata/hdf5/nested_groups.h5");
        for bytes in [dense_bytes, compact_bytes] {
            let file = Hdf5File::from_bytes(bytes).unwrap();
            let root = file.root_group().unwrap();
            let attrs = root.attributes().unwrap();
            for attr in &attrs {
                assert!(
                    root.has_attribute(&attr.name).unwrap(),
                    "expected has_attribute({:?}) == true",
                    attr.name
                );
            }
            assert!(!root.has_attribute("__definitely_missing_attr__").unwrap());
        }
    }
}
