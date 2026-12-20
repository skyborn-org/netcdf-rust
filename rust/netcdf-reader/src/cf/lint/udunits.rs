//! Pure-Rust UDUNITS-2 syntax parser and dimensional-compatibility subset.
//!
//! Zero C linkage, zero external crates, zero network access. Handles SI base
//! and derived units, SI prefixes, exponents (`m2`, `m^2`, `s-1`, `s**-1`),
//! compound products/quotients (`kg m-2 s-1`, `W/m^2`), parenthesized groups,
//! leading numeric scale factors (`1e-3 kg kg-1`), dimensionless aliases
//! (`1`, `%`, `percent`, `psu`, `count`), and CF time-epoch strings delegated
//! to `crate::cf::time::parse_time_units`.

use crate::cf::time::{parse_time_units, CfCalendar};
use crate::error::{Error, Result};

/// SI base + plane-angle dimensional exponent vector:
/// `[Length, Mass, Time, Temperature, Amount, Current, LuminousIntensity, Angle]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UnitDim {
    pub exponents: [i8; 8],
    pub is_time_epoch: bool,
}

impl UnitDim {
    pub const DIMENSIONLESS: Self = Self {
        exponents: [0; 8],
        is_time_epoch: false,
    };
    const LENGTH: Self = Self::basis(0);
    const MASS: Self = Self::basis(1);
    const TIME: Self = Self::basis(2);
    const TEMP: Self = Self::basis(3);
    const AMOUNT: Self = Self::basis(4);
    const CURRENT: Self = Self::basis(5);
    const LUM: Self = Self::basis(6);
    const ANGLE: Self = Self::basis(7);

    const fn basis(idx: usize) -> Self {
        let mut exponents = [0i8; 8];
        exponents[idx] = 1;
        Self {
            exponents,
            is_time_epoch: false,
        }
    }

    fn mul(self, rhs: Self) -> Result<Self> {
        let mut out = [0i8; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.exponents[i]
                .checked_add(rhs.exponents[i])
                .ok_or_else(|| Error::InvalidData("unit exponent overflow".to_string()))?;
        }
        Ok(Self {
            exponents: out,
            is_time_epoch: false,
        })
    }

    fn pow(self, exp: i8) -> Result<Self> {
        let mut out = [0i8; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.exponents[i]
                .checked_mul(exp)
                .ok_or_else(|| Error::InvalidData("unit exponent overflow".to_string()))?;
        }
        Ok(Self {
            exponents: out,
            is_time_epoch: false,
        })
    }

    fn div(self, rhs: Self) -> Result<Self> {
        self.mul(rhs.pow(-1)?)
    }

    /// True if both dimensions share the exact same physical exponents.
    pub fn compatible(self, other: Self) -> bool {
        self.exponents == other.exponents
    }
}

const FORCE: UnitDim = UnitDim {
    exponents: [1, 1, -2, 0, 0, 0, 0, 0],
    is_time_epoch: false,
};
const PRESSURE: UnitDim = UnitDim {
    exponents: [-1, 1, -2, 0, 0, 0, 0, 0],
    is_time_epoch: false,
};
const ENERGY: UnitDim = UnitDim {
    exponents: [2, 1, -2, 0, 0, 0, 0, 0],
    is_time_epoch: false,
};
const POWER: UnitDim = UnitDim {
    exponents: [2, 1, -3, 0, 0, 0, 0, 0],
    is_time_epoch: false,
};
const FREQ: UnitDim = UnitDim {
    exponents: [0, 0, -1, 0, 0, 0, 0, 0],
    is_time_epoch: false,
};
const CHARGE: UnitDim = UnitDim {
    exponents: [0, 0, 1, 0, 0, 1, 0, 0],
    is_time_epoch: false,
};
const VOLTAGE: UnitDim = UnitDim {
    exponents: [2, 1, -3, 0, 0, -1, 0, 0],
    is_time_epoch: false,
};
const RESISTANCE: UnitDim = UnitDim {
    exponents: [2, 1, -3, 0, 0, -2, 0, 0],
    is_time_epoch: false,
};
const CONDUCTANCE: UnitDim = UnitDim {
    exponents: [-2, -1, 3, 0, 0, 2, 0, 0],
    is_time_epoch: false,
};
const CAPACITANCE: UnitDim = UnitDim {
    exponents: [-2, -1, 4, 0, 0, 2, 0, 0],
    is_time_epoch: false,
};
const MAG_FLUX: UnitDim = UnitDim {
    exponents: [2, 1, -2, 0, 0, -1, 0, 0],
    is_time_epoch: false,
};
const MAG_FIELD: UnitDim = UnitDim {
    exponents: [0, 1, -2, 0, 0, -1, 0, 0],
    is_time_epoch: false,
};
const INDUCTANCE: UnitDim = UnitDim {
    exponents: [2, 1, -2, 0, 0, -2, 0, 0],
    is_time_epoch: false,
};
const VOLUME: UnitDim = UnitDim {
    exponents: [3, 0, 0, 0, 0, 0, 0, 0],
    is_time_epoch: false,
};
const AREA: UnitDim = UnitDim {
    exponents: [2, 0, 0, 0, 0, 0, 0, 0],
    is_time_epoch: false,
};
const ILLUMINANCE: UnitDim = UnitDim {
    exponents: [-2, 0, 0, 0, 0, 0, 1, 0],
    is_time_epoch: false,
};
const DOSE: UnitDim = UnitDim {
    exponents: [2, 0, -2, 0, 0, 0, 0, 0],
    is_time_epoch: false,
};
const CATALYTIC: UnitDim = UnitDim {
    exponents: [0, 0, -1, 0, 1, 0, 0, 0],
    is_time_epoch: false,
};
const TIME_EPOCH: UnitDim = UnitDim {
    exponents: [0, 0, 1, 0, 0, 0, 0, 0],
    is_time_epoch: true,
};

const KNOWN_UNITS: &[(&str, UnitDim, bool)] = &[
    // (symbol, dimension, allows_si_prefix)
    ("m", UnitDim::LENGTH, true),
    ("meter", UnitDim::LENGTH, true),
    ("meters", UnitDim::LENGTH, true),
    ("metre", UnitDim::LENGTH, true),
    ("metres", UnitDim::LENGTH, true),
    ("inch", UnitDim::LENGTH, false),
    ("foot", UnitDim::LENGTH, false),
    ("feet", UnitDim::LENGTH, false),
    ("mile", UnitDim::LENGTH, false),
    ("nautical_mile", UnitDim::LENGTH, false),
    ("g", UnitDim::MASS, true),
    ("gram", UnitDim::MASS, true),
    ("grams", UnitDim::MASS, true),
    ("gramme", UnitDim::MASS, true),
    ("t", UnitDim::MASS, false),
    ("tonne", UnitDim::MASS, true),
    ("tonnes", UnitDim::MASS, true),
    ("metric_ton", UnitDim::MASS, false),
    ("s", UnitDim::TIME, true),
    ("sec", UnitDim::TIME, true),
    ("secs", UnitDim::TIME, false),
    ("second", UnitDim::TIME, true),
    ("seconds", UnitDim::TIME, true),
    ("min", UnitDim::TIME, false),
    ("mins", UnitDim::TIME, false),
    ("minute", UnitDim::TIME, false),
    ("minutes", UnitDim::TIME, false),
    ("h", UnitDim::TIME, false),
    ("hr", UnitDim::TIME, false),
    ("hrs", UnitDim::TIME, false),
    ("hour", UnitDim::TIME, false),
    ("hours", UnitDim::TIME, false),
    ("d", UnitDim::TIME, false),
    ("day", UnitDim::TIME, false),
    ("days", UnitDim::TIME, false),
    ("week", UnitDim::TIME, false),
    ("weeks", UnitDim::TIME, false),
    ("month", UnitDim::TIME, false),
    ("months", UnitDim::TIME, false),
    ("yr", UnitDim::TIME, false),
    ("yrs", UnitDim::TIME, false),
    ("year", UnitDim::TIME, false),
    ("years", UnitDim::TIME, false),
    ("common_year", UnitDim::TIME, false),
    ("common_years", UnitDim::TIME, false),
    ("leap_year", UnitDim::TIME, false),
    ("leap_years", UnitDim::TIME, false),
    ("calendar_month", UnitDim::TIME, false),
    ("calendar_months", UnitDim::TIME, false),
    ("calendar_year", UnitDim::TIME, false),
    ("calendar_years", UnitDim::TIME, false),
    ("K", UnitDim::TEMP, true),
    ("kelvin", UnitDim::TEMP, true),
    ("kelvins", UnitDim::TEMP, true),
    ("degK", UnitDim::TEMP, false),
    ("deg_K", UnitDim::TEMP, false),
    ("degree_K", UnitDim::TEMP, false),
    ("degrees_K", UnitDim::TEMP, false),
    ("degC", UnitDim::TEMP, false),
    ("deg_C", UnitDim::TEMP, false),
    ("degree_C", UnitDim::TEMP, false),
    ("degrees_C", UnitDim::TEMP, false),
    ("degree_Celsius", UnitDim::TEMP, false),
    ("degrees_Celsius", UnitDim::TEMP, false),
    ("degree_celsius", UnitDim::TEMP, false),
    ("degrees_celsius", UnitDim::TEMP, false),
    ("Celsius", UnitDim::TEMP, false),
    ("celsius", UnitDim::TEMP, false),
    ("degF", UnitDim::TEMP, false),
    ("degree_F", UnitDim::TEMP, false),
    ("degree_Fahrenheit", UnitDim::TEMP, false),
    ("degrees_Fahrenheit", UnitDim::TEMP, false),
    ("mol", UnitDim::AMOUNT, true),
    ("mole", UnitDim::AMOUNT, true),
    ("moles", UnitDim::AMOUNT, true),
    ("A", UnitDim::CURRENT, true),
    ("amp", UnitDim::CURRENT, true),
    ("ampere", UnitDim::CURRENT, true),
    ("amperes", UnitDim::CURRENT, true),
    ("cd", UnitDim::LUM, true),
    ("candela", UnitDim::LUM, true),
    ("candelas", UnitDim::LUM, true),
    ("lm", UnitDim::LUM, true),
    ("lumen", UnitDim::LUM, true),
    ("lx", ILLUMINANCE, true),
    ("lux", ILLUMINANCE, true),
    ("rad", UnitDim::ANGLE, true),
    ("radian", UnitDim::ANGLE, true),
    ("radians", UnitDim::ANGLE, true),
    ("deg", UnitDim::ANGLE, false),
    ("degree", UnitDim::ANGLE, false),
    ("degrees", UnitDim::ANGLE, false),
    ("degree_north", UnitDim::ANGLE, false),
    ("degrees_north", UnitDim::ANGLE, false),
    ("degree_N", UnitDim::ANGLE, false),
    ("degrees_N", UnitDim::ANGLE, false),
    ("degreeN", UnitDim::ANGLE, false),
    ("degreesN", UnitDim::ANGLE, false),
    ("degree_east", UnitDim::ANGLE, false),
    ("degrees_east", UnitDim::ANGLE, false),
    ("degree_E", UnitDim::ANGLE, false),
    ("degrees_E", UnitDim::ANGLE, false),
    ("degreeE", UnitDim::ANGLE, false),
    ("degreesE", UnitDim::ANGLE, false),
    ("arc_degree", UnitDim::ANGLE, false),
    ("arcmin", UnitDim::ANGLE, false),
    ("arcsec", UnitDim::ANGLE, false),
    ("Hz", FREQ, true),
    ("hertz", FREQ, true),
    ("N", FORCE, true),
    ("newton", FORCE, true),
    ("newtons", FORCE, true),
    ("Pa", PRESSURE, true),
    ("pascal", PRESSURE, true),
    ("pascals", PRESSURE, true),
    ("bar", PRESSURE, true),
    ("bars", PRESSURE, true),
    ("mb", PRESSURE, false),
    ("atm", PRESSURE, false),
    ("atmosphere", PRESSURE, false),
    ("torr", PRESSURE, false),
    ("J", ENERGY, true),
    ("joule", ENERGY, true),
    ("joules", ENERGY, true),
    ("cal", ENERGY, true),
    ("calorie", ENERGY, true),
    ("W", POWER, true),
    ("watt", POWER, true),
    ("watts", POWER, true),
    ("C", CHARGE, true),
    ("coulomb", CHARGE, true),
    ("V", VOLTAGE, true),
    ("volt", VOLTAGE, true),
    ("Ohm", RESISTANCE, true),
    ("ohm", RESISTANCE, true),
    ("S", CONDUCTANCE, true),
    ("siemens", CONDUCTANCE, true),
    ("F", CAPACITANCE, true),
    ("farad", CAPACITANCE, true),
    ("Wb", MAG_FLUX, true),
    ("weber", MAG_FLUX, true),
    ("T", MAG_FIELD, true),
    ("tesla", MAG_FIELD, true),
    ("H", INDUCTANCE, true),
    ("henry", INDUCTANCE, true),
    ("Bq", FREQ, true),
    ("Gy", DOSE, true),
    ("Sv", DOSE, true),
    ("kat", CATALYTIC, true),
    ("l", VOLUME, true),
    ("L", VOLUME, true),
    ("liter", VOLUME, true),
    ("liters", VOLUME, true),
    ("litre", VOLUME, true),
    ("litres", VOLUME, true),
    ("ha", AREA, false),
    ("hectare", AREA, false),
    (
        "knot",
        UnitDim {
            exponents: [1, 0, -1, 0, 0, 0, 0, 0],
            is_time_epoch: false,
        },
        false,
    ),
    (
        "knots",
        UnitDim {
            exponents: [1, 0, -1, 0, 0, 0, 0, 0],
            is_time_epoch: false,
        },
        false,
    ),
    ("percent", UnitDim::DIMENSIONLESS, false),
    ("%", UnitDim::DIMENSIONLESS, false),
    ("permille", UnitDim::DIMENSIONLESS, false),
    ("ppm", UnitDim::DIMENSIONLESS, false),
    ("ppb", UnitDim::DIMENSIONLESS, false),
    ("ppt", UnitDim::DIMENSIONLESS, false),
    ("psu", UnitDim::DIMENSIONLESS, false),
    ("PSU", UnitDim::DIMENSIONLESS, false),
    ("count", UnitDim::DIMENSIONLESS, false),
    ("counts", UnitDim::DIMENSIONLESS, false),
    ("fraction", UnitDim::DIMENSIONLESS, false),
    ("unitless", UnitDim::DIMENSIONLESS, false),
    ("dB", UnitDim::DIMENSIONLESS, false),
    ("sr", UnitDim::DIMENSIONLESS, false),
    ("steradian", UnitDim::DIMENSIONLESS, false),
    ("steradians", UnitDim::DIMENSIONLESS, false),
    ("dobson", UnitDim::DIMENSIONLESS, false),
    ("DU", UnitDim::DIMENSIONLESS, false),
    (
        "Sv_vol",
        UnitDim {
            exponents: [3, 0, -1, 0, 0, 0, 0, 0],
            is_time_epoch: false,
        },
        false,
    ),
];

const SHORT_PREFIXES: &[&str] = &[
    "da", "Q", "R", "Y", "Z", "E", "P", "T", "G", "M", "k", "h", "d", "c", "m", "u", "µ", "μ", "n",
    "p", "f", "a", "z", "y", "r", "q",
];

const LONG_PREFIXES: &[&str] = &[
    "quetta", "ronna", "yotta", "zetta", "exa", "peta", "tera", "giga", "mega", "kilo", "hecto",
    "deca", "deka", "deci", "centi", "milli", "micro", "nano", "pico", "femto", "atto", "zepto",
    "yocto", "ronto", "quecto",
];

fn lookup_atom(token: &str) -> Option<UnitDim> {
    if let Some((_, dim, _)) = KNOWN_UNITS.iter().find(|(sym, _, _)| *sym == token) {
        return Some(*dim);
    }
    if token.eq_ignore_ascii_case("degc")
        || token.eq_ignore_ascii_case("degk")
        || token.eq_ignore_ascii_case("degree_north")
        || token.eq_ignore_ascii_case("degrees_north")
        || token.eq_ignore_ascii_case("degree_east")
        || token.eq_ignore_ascii_case("degrees_east")
    {
        let lower = token.to_ascii_lowercase();
        if lower.contains("degc") {
            return Some(UnitDim::TEMP);
        }
        if lower.contains("degk") {
            return Some(UnitDim::TEMP);
        }
        return Some(UnitDim::ANGLE);
    }
    for prefix in LONG_PREFIXES {
        if let Some(rest) = token.strip_prefix(prefix) {
            if let Some((_, dim, true)) = KNOWN_UNITS.iter().find(|(sym, _, _)| *sym == rest) {
                return Some(*dim);
            }
        }
    }
    for prefix in SHORT_PREFIXES {
        if let Some(rest) = token.strip_prefix(prefix) {
            if let Some((_, dim, true)) = KNOWN_UNITS.iter().find(|(sym, _, _)| *sym == rest) {
                return Some(*dim);
            }
        }
    }
    None
}

fn is_number_start(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.first().is_some_and(u8::is_ascii_digit)
        || (bytes.first() == Some(&b'.') && bytes.get(1).is_some_and(u8::is_ascii_digit))
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            depth: 0,
        }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        let len = self
            .rest()
            .bytes()
            .take_while(u8::is_ascii_whitespace)
            .count();
        self.pos += len;
    }

    fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn parse_signed_int(&mut self) -> Result<Option<i8>> {
        self.skip_ws();
        let start = self.pos;
        if matches!(self.peek_char(), Some('+' | '-')) {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while self.peek_char().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.pos == digits_start {
            self.pos = start;
            return Ok(None);
        }
        let val: i8 = self.src[start..self.pos].parse().map_err(|_| {
            Error::InvalidData(format!("unit exponent out of range in '{}'", self.src))
        })?;
        Ok(Some(val))
    }

    fn parse_number(&mut self) -> Result<()> {
        let start = self.pos;
        while self
            .peek_char()
            .is_some_and(|c| c.is_ascii_digit() || c == '.')
        {
            self.pos += 1;
        }
        if matches!(self.peek_char(), Some('e' | 'E')) {
            let save = self.pos;
            self.pos += 1;
            if matches!(self.peek_char(), Some('+' | '-')) {
                self.pos += 1;
            }
            let dstart = self.pos;
            while self.peek_char().is_some_and(|c| c.is_ascii_digit()) {
                self.pos += 1;
            }
            if self.pos == dstart {
                self.pos = save;
            }
        }
        let slice = &self.src[start..self.pos];
        slice.parse::<f64>().map_err(|_| {
            Error::InvalidData(format!("invalid numeric factor '{slice}' in units"))
        })?;
        Ok(())
    }

    fn parse_expr(&mut self) -> Result<UnitDim> {
        let mut acc = self.parse_factor()?;
        loop {
            self.skip_ws();
            let Some(ch) = self.peek_char() else {
                break;
            };
            if ch == ')' {
                break;
            }
            if ch == '/' {
                self.pos += 1;
                let rhs = self.parse_factor()?;
                acc = acc.div(rhs)?;
            } else if ch == '*' || ch == '.' || ch == '·' {
                self.pos += ch.len_utf8();
                let rhs = self.parse_factor()?;
                acc = acc.mul(rhs)?;
            } else {
                let rhs = self.parse_factor()?;
                acc = acc.mul(rhs)?;
            }
        }
        Ok(acc)
    }

    fn parse_factor(&mut self) -> Result<UnitDim> {
        self.skip_ws();
        let base = if self.peek_char() == Some('(') {
            self.depth += 1;
            if self.depth > 32 {
                return Err(Error::InvalidData(
                    "unit expression nesting exceeds limit".to_string(),
                ));
            }
            self.pos += 1;
            let inner = self.parse_expr()?;
            self.skip_ws();
            if self.peek_char() != Some(')') {
                return Err(Error::InvalidData(format!(
                    "unclosed '(' in unit string '{}'",
                    self.src
                )));
            }
            self.pos += 1;
            self.depth -= 1;
            inner
        } else if is_number_start(self.rest()) {
            self.parse_number()?;
            UnitDim::DIMENSIONLESS
        } else {
            self.parse_atom_with_glued_exp()?
        };

        self.skip_ws();
        if self.rest().starts_with("**") {
            self.pos += 2;
            let exp = self.parse_signed_int()?.ok_or_else(|| {
                Error::InvalidData(format!("missing exponent after '**' in '{}'", self.src))
            })?;
            return base.pow(exp);
        }
        if self.peek_char() == Some('^') {
            self.pos += 1;
            let exp = self.parse_signed_int()?.ok_or_else(|| {
                Error::InvalidData(format!("missing exponent after '^' in '{}'", self.src))
            })?;
            return base.pow(exp);
        }
        Ok(base)
    }

    fn parse_atom_with_glued_exp(&mut self) -> Result<UnitDim> {
        let start = self.pos;
        if self.peek_char() == Some('%') {
            self.pos += 1;
            return Ok(UnitDim::DIMENSIONLESS);
        }
        while let Some(ch) = self.peek_char() {
            if ch.is_alphabetic() || ch == '_' || ch == 'µ' || ch == 'μ' {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        let atom = &self.src[start..self.pos];
        if atom.is_empty() {
            return Err(Error::InvalidData(format!(
                "unexpected token at '{}' in unit string '{}'",
                self.rest(),
                self.src
            )));
        }
        let dim = lookup_atom(atom).ok_or_else(|| {
            Error::InvalidData(format!(
                "unrecognized unit symbol '{atom}' in '{}'",
                self.src
            ))
        })?;
        // Handle glued integer exponents such as `m2`, `s-1`, `m-2`.
        if matches!(self.peek_char(), Some('+' | '-' | '0'..='9')) {
            if let Some(exp) = self.parse_signed_int()? {
                return dim.pow(exp);
            }
        }
        Ok(dim)
    }
}

/// Parse a CF/UDUNITS-2 unit string into its SI dimensional signature.
///
/// Reference-epoch strings (`"<unit> since <date>"`) are validated directly
/// through [`crate::cf::time::parse_time_units`].
pub fn parse_unit(raw: &str) -> Result<UnitDim> {
    parse_unit_with_calendar(raw, CfCalendar::Standard)
}

pub(crate) fn parse_unit_with_calendar(raw: &str, calendar: CfCalendar) -> Result<UnitDim> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(UnitDim::DIMENSIONLESS);
    }
    if trimmed
        .split_whitespace()
        .any(|tok| tok.eq_ignore_ascii_case("since"))
    {
        parse_time_units(trimmed, calendar)?;
        return Ok(TIME_EPOCH);
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(lower.as_str(), "day as %y%m%d.%f" | "day as %y%m%d") {
        return Ok(TIME_EPOCH);
    }
    let mut parser = Parser::new(trimmed);
    let dim = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != trimmed.len() {
        return Err(Error::InvalidData(format!(
            "trailing characters '{}' in unit string '{raw}'",
            &trimmed[parser.pos..]
        )));
    }
    Ok(dim)
}

/// Verify dimensional compatibility between a variable's `units` and a CF canonical unit.
pub fn units_compatible(actual: &str, canonical: &str) -> Result<bool> {
    let a = parse_unit(actual)?;
    let c = parse_unit(canonical)?;
    Ok(a.compatible(c))
}
