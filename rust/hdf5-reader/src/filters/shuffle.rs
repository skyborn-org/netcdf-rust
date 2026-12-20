//! Re-exports the shared SIMD HDF5 shuffle/unshuffle implementation from `hdf5-core`.

pub use hdf5_core::shuffle::{unshuffle, unshuffle_and_swap_into, unshuffle_into};

#[cfg(test)]
mod tests {
    use super::*;

    fn shuffle(data: &[u8], element_size: usize) -> Vec<u8> {
        let mut out = Vec::new();
        hdf5_core::shuffle::shuffle_into(data, element_size, &mut out);
        out
    }

    #[test]
    fn roundtrip_4byte() {
        let original: Vec<u8> = vec![
            0x01, 0x02, 0x03, 0x04, // element 0
            0x05, 0x06, 0x07, 0x08, // element 1
            0x09, 0x0A, 0x0B, 0x0C, // element 2
        ];
        let shuffled = shuffle(&original, 4);
        assert_eq!(
            shuffled,
            vec![0x01, 0x05, 0x09, 0x02, 0x06, 0x0A, 0x03, 0x07, 0x0B, 0x04, 0x08, 0x0C]
        );

        let unshuffled = unshuffle(&shuffled, 4);
        assert_eq!(unshuffled, original);
    }

    #[test]
    fn simd_and_tail_roundtrip_for_2_4_8_and_odd_sizes() {
        let mut scratch = Vec::new();
        for elem_size in [2usize, 3, 4, 8] {
            for count in [0usize, 1, 15, 16, 17, 37] {
                let mut original: Vec<u8> = (0..(count * elem_size))
                    .map(|i| (i.wrapping_mul(37).wrapping_add(13)) as u8)
                    .collect();
                if elem_size > 1 && count > 0 {
                    original.extend_from_slice(&[0xEE, 0xDD][..1.min(elem_size - 1)]);
                }
                let shuffled = shuffle(&original, elem_size);
                unshuffle_into(&shuffled, elem_size, &mut scratch);
                assert_eq!(scratch, original, "elem_size={elem_size}, count={count}");

                unshuffle_and_swap_into(&shuffled, elem_size, &mut scratch);
                let mut expected_swapped = original.clone();
                for chunk in expected_swapped.chunks_exact_mut(elem_size) {
                    chunk.reverse();
                }
                assert_eq!(
                    scratch, expected_swapped,
                    "swap elem_size={elem_size}, count={count}"
                );
            }
        }
    }

    #[test]
    fn single_element() {
        let data = vec![0x01, 0x02, 0x03, 0x04];
        assert_eq!(unshuffle(&data, 4), data);
    }

    #[test]
    fn element_size_1() {
        let data = vec![0x01, 0x02, 0x03];
        assert_eq!(unshuffle(&data, 1), data);
    }
}
