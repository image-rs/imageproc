//! Functions for detecting edges in images.

use crate::definitions::{HasBlack, HasWhite, Image};
use crate::filter::{filter_clamped, gaussian_blur_f32};
use crate::kernel::{self};
use image::{GenericImageView, GrayImage, Luma};
use std::f32;

/// Runs the canny edge detection algorithm.
///
/// Returns a binary image where edge pixels have a value of 255
///  and non-edge pixels a value of 0.
///
/// # Params
///
/// - `low_threshold`: Low threshold for the hysteresis procedure.
///   Edges with a strength higher than the low threshold will appear
///   in the output image, if there are strong edges nearby.
/// - `high_threshold`: High threshold for the hysteresis procedure.
///   Edges with a strength higher than the high threshold will always
///   appear as edges in the output image.
///
/// The greatest possible edge strength (and so largest sensible threshold)
/// is`sqrt(5) * 2 * 255`, or approximately 1140.39.
///
/// This odd looking value is the result of using a standard
/// definition of edge strength: the strength of an edge at a point `p` is
/// defined to be `sqrt(dx^2 + dy^2)`, where `dx` and `dy` are the values
/// of the horizontal and vertical Sobel gradients at `p`.
pub fn canny(image: &GrayImage, low_threshold: f32, high_threshold: f32) -> GrayImage {
    assert!(high_threshold >= low_threshold);
    // Heavily based on the implementation proposed by wikipedia.
    // 1. Gaussian blur.
    const SIGMA: f32 = 1.4;
    let blurred = gaussian_blur_f32(image, SIGMA);

    // 2. Intensity of gradients.
    let gx = filter_clamped(&blurred, kernel::SOBEL_HORIZONTAL_3X3);
    let gy = filter_clamped(&blurred, kernel::SOBEL_VERTICAL_3X3);
    let g: Vec<f32> = gx
        .iter()
        .zip(gy.iter())
        .map(|(h, v)| (*h as f32).hypot(*v as f32))
        .collect::<Vec<f32>>();

    let g = Image::from_raw(image.width(), image.height(), g).unwrap();

    // 3. Non-maximum-suppression (Make edges thinner)
    let thinned = non_maximum_suppression(&g, &gx, &gy);

    // 4. Hysteresis to filter out edges based on thresholds.
    hysteresis(&thinned, low_threshold, high_threshold)
}

/// Finds local maxima to make the edges thinner.
fn non_maximum_suppression(
    g: &Image<Luma<f32>>,
    gx: &Image<Luma<i16>>,
    gy: &Image<Luma<i16>>,
) -> Image<Luma<f32>> {
    const RADIANS_TO_DEGREES: f32 = 180f32 / f32::consts::PI;
    let mut out = Image::from_pixel(g.width(), g.height(), Luma([0.0]));
    for y in 1..g.height().saturating_sub(1) {
        for x in 1..g.width().saturating_sub(1) {
            let x_gradient = gx[(x, y)][0] as f32;
            let y_gradient = gy[(x, y)][0] as f32;
            let mut angle = (y_gradient).atan2(x_gradient) * RADIANS_TO_DEGREES;
            if angle < 0.0 {
                angle += 180.0
            }
            // Clamp angle.
            let clamped_angle = if !(22.5..157.5).contains(&angle) {
                0
            } else if (22.5..67.5).contains(&angle) {
                45
            } else if (67.5..112.5).contains(&angle) {
                90
            } else if (112.5..157.5).contains(&angle) {
                135
            } else {
                unreachable!()
            };

            // Get the two perpendicular neighbors.
            let (cmp1, cmp2) = unsafe {
                match clamped_angle {
                    0 => (g.unsafe_get_pixel(x - 1, y), g.unsafe_get_pixel(x + 1, y)),
                    45 => (
                        g.unsafe_get_pixel(x + 1, y + 1),
                        g.unsafe_get_pixel(x - 1, y - 1),
                    ),
                    90 => (g.unsafe_get_pixel(x, y - 1), g.unsafe_get_pixel(x, y + 1)),
                    135 => (
                        g.unsafe_get_pixel(x - 1, y + 1),
                        g.unsafe_get_pixel(x + 1, y - 1),
                    ),
                    _ => unreachable!(),
                }
            };
            let pixel = *g.get_pixel(x, y);
            // If the pixel is not a local maximum, suppress it.
            if pixel[0] < cmp1[0] || pixel[0] < cmp2[0] {
                out.put_pixel(x, y, Luma([0.0]));
            } else {
                out.put_pixel(x, y, pixel);
            }
        }
    }
    out
}

/// Filter out edges with the thresholds.
/// Non-recursive breadth-first search.
fn hysteresis(input: &Image<Luma<f32>>, low_thresh: f32, high_thresh: f32) -> Image<Luma<u8>> {
    let max_brightness = Luma::white();
    let min_brightness = Luma::black();
    let width = input.width();
    let height = input.height();
    // Init output image as all black.
    let mut out = Image::from_pixel(width, height, min_brightness);
    // Stack. Possible optimization: Use previously allocated memory, i.e. gx.
    let mut edges = Vec::with_capacity(((width * height) / 2) as usize);
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let inp_pix = *input.get_pixel(x, y);
            let out_pix = *out.get_pixel(x, y);
            // If the edge strength is higher than high_thresh, mark it as an edge.
            if inp_pix[0] >= high_thresh && out_pix[0] == 0 {
                out.put_pixel(x, y, max_brightness);
                edges.push((x, y));
                // Track neighbors until no neighbor is >= low_thresh.
                while let Some((nx, ny)) = edges.pop() {
                    // Neighbors of (nx, ny). Checked arithmetic avoids underflow when
                    // low_thresh is 0 and the search reaches the image border.
                    let neighbor_indices = [
                        (nx.checked_add(1), Some(ny)),
                        (nx.checked_add(1), ny.checked_add(1)),
                        (Some(nx), ny.checked_add(1)),
                        (nx.checked_sub(1), ny.checked_sub(1)),
                        (nx.checked_sub(1), Some(ny)),
                        (nx.checked_sub(1), ny.checked_add(1)),
                    ];

                    for &(ox, oy) in &neighbor_indices {
                        let (Some(x), Some(y)) = (ox, oy) else {
                            continue;
                        };
                        if x >= width || y >= height {
                            continue;
                        }
                        let in_neighbor = *input.get_pixel(x, y);
                        let out_neighbor = *out.get_pixel(x, y);
                        if in_neighbor[0] >= low_thresh && out_neighbor[0] == 0 {
                            out.put_pixel(x, y, max_brightness);
                            edges.push((x, y));
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::canny;
    use crate::definitions::HasWhite;
    use crate::drawing::draw_filled_rect_mut;
    use crate::rect::Rect;
    use image::{GrayImage, Luma};

    /// Regression test for https://github.com/image-rs/imageproc/issues/705
    ///
    /// With both thresholds at 0.0 every non-suppressed gradient is treated as a strong
    /// edge and hysteresis walks to the image border. Neighbor coordinates used to be
    /// computed with wrapping `u32` subtraction, which panicked on overflow.
    #[test]
    fn canny_zero_thresholds_does_not_panic() {
        let image = GrayImage::new(10, 10);
        let edges = canny(&image, 0.0, 0.0);
        assert_eq!(edges.dimensions(), (10, 10));
    }

    #[test]
    fn canny_zero_thresholds_on_non_uniform_image() {
        let mut image = GrayImage::new(32, 32);
        draw_filled_rect_mut(&mut image, Rect::at(8, 8).of_size(16, 16), Luma::white());
        let edges = canny(&image, 0.0, 0.0);
        assert_eq!(edges.dimensions(), (32, 32));
        // A non-uniform image should produce at least one edge pixel.
        assert!(edges.iter().any(|&p| p > 0));
    }

    #[test]
    fn canny_empty_image_does_not_panic() {
        for (width, height) in [(0, 0), (0, 5), (5, 0)] {
            let image = GrayImage::new(width, height);
            let edges = canny(&image, 10.0, 20.0);
            assert_eq!(edges.dimensions(), (width, height));
        }
    }

    #[test]
    fn canny_low_threshold_zero_does_not_panic() {
        let mut image = GrayImage::new(32, 32);
        draw_filled_rect_mut(&mut image, Rect::at(8, 8).of_size(16, 16), Luma::white());
        let edges = canny(&image, 0.0, 50.0);
        assert_eq!(edges.dimensions(), (32, 32));
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod benches {
    use super::canny;
    use crate::drawing::draw_filled_rect_mut;
    use crate::rect::Rect;
    use ::test;
    use image::{GrayImage, Luma};

    fn edge_detect_bench_image(width: u32, height: u32) -> GrayImage {
        let mut image = GrayImage::new(width, height);
        let (w, h) = (width as i32, height as i32);
        let large = Rect::at(w / 4, h / 4).of_size(width / 2, height / 2);
        let small = Rect::at(9, 9).of_size(3, 3);

        draw_filled_rect_mut(&mut image, large, Luma([255]));
        draw_filled_rect_mut(&mut image, small, Luma([255]));

        image
    }

    #[bench]
    fn bench_canny(b: &mut test::Bencher) {
        let image = edge_detect_bench_image(250, 250);
        b.iter(|| {
            let output = canny(&image, 250.0, 300.0);
            test::black_box(output);
        });
    }
}
