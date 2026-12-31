//! Assorted mathematical helper functions.

/// L1 norm of a vector.
pub fn l1_norm(xs: &[f32]) -> f32 {
    xs.iter().fold(0f32, |acc, x| acc + x.abs())
}

/// L2 norm of a vector.
pub fn l2_norm(xs: &[f32]) -> f32 {
    // Every finite f32 square fits in f64, including squares of subnormals.
    xs.iter()
        .map(|&x| {
            let x = f64::from(x);
            x * x
        })
        .sum::<f64>()
        .sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l1_norm() {
        assert_eq!(l1_norm(&[]), 0.0);
        assert_eq!(l1_norm(&[1.0, -2.0, 3.5]), 6.5);
    }

    #[test]
    fn l2_norm_preserves_extreme_magnitudes() {
        for x in [f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)] {
            assert_eq!(l2_norm(&[-x]), x);
        }
        let scale = 2.0_f32.powi(100);
        assert_eq!(l2_norm(&[3.0 * scale, -4.0 * scale]), 5.0 * scale);
    }

    #[test]
    fn test_l2_norm() {
        assert_eq!(l2_norm(&[]), 0.0);
        assert_approx_eq!(l2_norm(&[3.0, 4.0]), 5.0);
        assert_approx_eq!(l2_norm(&[1.0, -2.0, 2.0]), 3.0);
    }
}
