#[cfg(feature = "rayon")]
use super::filter_clamped_parallel;
use super::{filter_clamped, gaussian_blur_f32};
use crate::{
    definitions::{Clamp, Image},
    kernel::Kernel,
    map::{map_pixels2, map_subpixels},
};
use image::{GrayImage, Luma};

/// Sharpens a grayscale image by applying a 3x3 approximation to the Laplacian.
#[must_use = "the function does not modify the original image"]
pub fn sharpen3x3(image: &GrayImage) -> GrayImage {
    let identity_minus_laplacian = Kernel::new(&[0, -1, 0, -1, 5, -1, 0, -1, 0], 3, 3);
    filter_clamped(image, identity_minus_laplacian)
}
#[must_use = "the function does not modify the original image"]
#[cfg(feature = "rayon")]
#[doc = generate_parallel_doc_comment!("sharpen3x3")]
pub fn sharpen3x3_parallel(image: &GrayImage) -> GrayImage {
    let identity_minus_laplacian = Kernel::new(&[0, -1, 0, -1, 5, -1, 0, -1, 0], 3, 3);
    filter_clamped_parallel(image, identity_minus_laplacian)
}

/// Sharpens a grayscale image using a Gaussian as a low-pass filter.
///
/// * `sigma` is the standard deviation of the Gaussian filter used.
/// * `amount` controls the level of sharpening. `output = input + amount * edges`.
// TODO: remove unnecessary allocations, support colour images
#[must_use = "the function does not modify the original image"]
pub fn sharpen_gaussian(image: &GrayImage, sigma: f32, amount: f32) -> GrayImage {
    let image = map_subpixels(image, |x| x as f32);
    let smooth: Image<Luma<f32>> = gaussian_blur_f32(&image, sigma);
    map_pixels2(&image, &smooth, |p, q| {
        let v = (1.0 + amount) * p[0] - amount * q[0];
        Luma([<u8 as Clamp<f32>>::clamp(v)])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sharpen3x3_replicates_edges_and_clamps() {
        let image = gray_image!(0, 100, 160, 255);
        assert_pixels_eq!(sharpen3x3(&image), gray_image!(0, 140, 125, 255));
    }

    #[test]
    fn test_sharpen_gaussian_fractional_amount() {
        let image = gray_image!(0, 100, 200, 100, 0);
        // At sigma 1 the blurred inner pixels are approximately 94.55, 129.36, 94.55.
        let expected = gray_image!(0, 102, 235, 102, 0);
        assert_pixels_eq!(sharpen_gaussian(&image, 1.0, 0.5), expected);
    }

    #[test]
    fn test_sharpen_gaussian_clamps_both_extremes() {
        let image = gray_image!(10, 245; 245, 10);
        let expected = gray_image!(0, 255; 255, 0);
        assert_pixels_eq!(sharpen_gaussian(&image, 1.0, 1.0), expected);
    }

    #[test]
    #[should_panic(expected = "sigma must be > 0.0")]
    fn test_sharpen_gaussian_rejects_zero_sigma() {
        let _ = sharpen_gaussian(&GrayImage::new(1, 1), 0.0, 1.0);
    }

    #[test]
    #[cfg(feature = "rayon")]
    fn test_sharpen3x3_parallel_matches_sharpen3x3() {
        let image = gray_image!(
            1, 2, 3;
            4, 5, 6;
            7, 8, 9);

        let expected = sharpen3x3(&image);
        let actual = sharpen3x3_parallel(&image);

        assert_pixels_eq!(actual, expected);
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod proptests {
    use super::*;
    use crate::proptest_utils::arbitrary_image;
    use proptest::prelude::*;

    // Sample the nearest border pixel outside the image.
    fn sample(image: &GrayImage, x: i32, y: i32) -> i32 {
        let x = x.clamp(0, image.width() as i32 - 1);
        let y = y.clamp(0, image.height() as i32 - 1);
        i32::from(image.get_pixel(x as u32, y as u32)[0])
    }

    proptest! {
        #[test]
        fn sharpen3x3_matches_four_neighbor_difference(
            image in arbitrary_image::<Luma<u8>>(1..20, 1..20),
        ) {
            let expected = GrayImage::from_fn(image.width(), image.height(), |x, y| {
                let (x, y) = (x as i32, y as i32);
                let center = sample(&image, x, y);
                let mut value = center;
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    value += center - sample(&image, x + dx, y + dy);
                }
                Luma([value.clamp(0, 255) as u8])
            });
            prop_assert_eq!(sharpen3x3(&image), expected);
        }

        #[test]
        fn sharpen_gaussian_zero_amount_is_identity(
            image in arbitrary_image::<Luma<u8>>(0..20, 0..20),
            sigma in 0.25f32..3.0,
        ) {
            prop_assert_eq!(sharpen_gaussian(&image, sigma, 0.0), image);
        }

        #[test]
        fn sharpen_gaussian_matches_direct_2d_convolution(
            image in arbitrary_image::<Luma<u8>>(1..10, 1..10),
            sigma in 0.25f32..2.0, amount in 0.0f32..3.0,
        ) {
            let actual = sharpen_gaussian(&image, sigma, amount);
            prop_assert_eq!(actual.dimensions(), image.dimensions());
            let radius = (2.0 * sigma).ceil() as i32;
            let variance = f64::from(sigma).powi(2);
            for (x, y, pixel) in actual.enumerate_pixels() {
                let (x, y) = (x as i32, y as i32);
                let mut sum = 0.0;
                let mut weights = 0.0;
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        let distance_sq = f64::from(dx * dx + dy * dy);
                        let weight = (-distance_sq / (2.0 * variance)).exp();
                        sum += weight * f64::from(sample(&image, x + dx, y + dy));
                        weights += weight;
                    }
                }
                let center = f64::from(sample(&image, x, y));
                let expected = (center + f64::from(amount) * (center - sum / weights)) as u8;
                // Rounding in the separable f32 blur can cross an integer boundary.
                prop_assert!(pixel[0].abs_diff(expected) <= 1,
                    "at ({}, {}): got {}, expected {}", x, y, pixel[0], expected);
            }
        }

        #[test]
        #[cfg(feature = "rayon")]
        fn proptest_sharpen3x3_parallel_matches_sharpen3x3(
            img in arbitrary_image::<Luma<u8>>(0..30, 0..30),
        ) {
            let expected = sharpen3x3(&img);
            let actual = sharpen3x3_parallel(&img);

            prop_assert_eq!(actual, expected);
        }
    }
}
