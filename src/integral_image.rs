//! Functions for computing [integral images](https://en.wikipedia.org/wiki/Summed_area_table)
//! and running sums of rows and columns.

use crate::definitions::Image;
use crate::map::{ChannelMap, WithChannel};
use image::{GenericImageView, GrayImage, Luma, Pixel, Primitive, Rgb, Rgba};
use std::ops::AddAssign;

/// Computes the 2d running sum of an image. Channels are summed independently.
///
/// An integral image I has width and height one greater than its source image F,
/// and is defined by I(x, y) = sum of F(x', y') for x' < x, y' < y, i.e. each pixel
/// in the integral image contains the sum of the pixel intensities of all input pixels
/// that are strictly above it and strictly to its left. In particular, the left column
/// and top row of an integral image are all 0, and the value of the bottom right pixel of
/// an integral image is equal to the sum of all pixels in the source image.
///
/// Integral images have the helpful property of allowing us to
/// compute the sum of pixel intensities in a rectangular region of an image
/// in constant time. Specifically, given a rectangle [l, r] * [t, b] in F,
/// the sum of the pixels in this rectangle is
/// I(r + 1, b + 1) - I(r + 1, t) - I(l, b + 1) + I(l, t).
///
/// # Examples
/// ```
/// # extern crate image;
/// # #[macro_use]
/// # extern crate imageproc;
/// # fn main() {
/// use imageproc::integral_image::{integral_image, sum_image_pixels};
///
/// let image = gray_image!(
///     1, 2, 3;
///     4, 5, 6);
///
/// let integral = gray_image!(type: u32,
///     0,  0,  0,  0;
///     0,  1,  3,  6;
///     0,  5, 12, 21);
///
/// assert_pixels_eq!(integral_image::<_, u32>(&image), integral);
///
/// // Compute the sum of all pixels in the right two columns
/// assert_eq!(sum_image_pixels(&integral, 1, 0, 2, 1)[0], 2 + 3 + 5 + 6);
///
/// // Compute the sum of all pixels in the top row
/// assert_eq!(sum_image_pixels(&integral, 0, 0, 2, 0)[0], 1 + 2 + 3);
/// # }
/// ```
pub fn integral_image<P, T>(image: &Image<P>) -> Image<ChannelMap<P, T>>
where
    P: Pixel<Subpixel = u8> + WithChannel<T>,
    T: From<u8> + Primitive + AddAssign,
{
    integral_image_impl(image, false)
}

/// Computes the 2d running sum of the squares of the intensities in an image. Channels are summed
/// independently.
///
/// See the [`integral_image()`] documentation for more information on integral images.
///
/// # Examples
/// ```
/// # extern crate image;
/// # #[macro_use]
/// # extern crate imageproc;
/// # fn main() {
/// use imageproc::integral_image::{integral_squared_image, sum_image_pixels};
///
/// let image = gray_image!(
///     1, 2, 3;
///     4, 5, 6);
///
/// let integral = gray_image!(type: u32,
///     0,  0,  0,  0;
///     0,  1,  5, 14;
///     0, 17, 46, 91);
///
/// assert_pixels_eq!(integral_squared_image::<_, u32>(&image), integral);
///
/// // Compute the sum of the squares of all pixels in the right two columns
/// assert_eq!(sum_image_pixels(&integral, 1, 0, 2, 1)[0], 4 + 9 + 25 + 36);
///
/// // Compute the sum of the squares of all pixels in the top row
/// assert_eq!(sum_image_pixels(&integral, 0, 0, 2, 0)[0], 1 + 4 + 9);
/// # }
/// ```
pub fn integral_squared_image<P, T>(image: &Image<P>) -> Image<ChannelMap<P, T>>
where
    P: Pixel<Subpixel = u8> + WithChannel<T>,
    T: From<u8> + Primitive + AddAssign,
{
    integral_image_impl(image, true)
}

/// Implementation of `integral_image` and `integral_squared_image`.
fn integral_image_impl<P, T>(image: &Image<P>, square: bool) -> Image<ChannelMap<P, T>>
where
    P: Pixel<Subpixel = u8> + WithChannel<T>,
    T: From<u8> + Primitive + AddAssign,
{
    // TODO: Make faster, add a new IntegralImage type
    // TODO: to make it harder to make off-by-one errors when computing sums of regions.
    let (in_width, in_height) = image.dimensions();
    let out_width = in_width + 1;
    let out_height = in_height + 1;

    let mut out = Image::new(out_width, out_height);

    if in_width == 0 || in_height == 0 {
        return out;
    }

    let zero = T::zero();
    let mut sum = vec![zero; P::CHANNEL_COUNT as usize];
    for y in 0..in_height {
        sum.iter_mut().for_each(|x| {
            *x = zero;
        });
        for x in 0..in_width {
            // JUSTIFICATION
            //  Benefit
            //      Using checked indexing here makes bench_integral_image_rgb take 1.05x as long
            //      (The results are noisy, but this seems to be reproducible. I've not checked the generated assembly.)
            //  Correctness
            //      x and y are within bounds by definition of in_width and in_height
            let input = unsafe { image.unsafe_get_pixel(x, y) };
            for (s, &c) in sum.iter_mut().zip(input.channels()) {
                let pix: T = c.into();
                *s += if square { pix * pix } else { pix };
            }

            // JUSTIFICATION
            //  Benefit
            //      Using checked indexing here makes bench_integral_image_rgb take 1.05x as long
            //      (The results are noisy, but this seems to be reproducible. I've not checked the generated assembly.)
            //  Correctness
            //      0 <= x < in_width, 0 <= y < in_height and out has width in_width + 1 and height in_height + 1
            let above = unsafe { out.unsafe_get_pixel(x + 1, y) };
            // For some reason there's no unsafe_get_pixel_mut, so to update the existing
            // pixel here we need to use the method with bounds checking
            let current = out.get_pixel_mut(x + 1, y + 1);
            // Using zip here makes this slower.
            for c in 0..P::CHANNEL_COUNT as usize {
                current.channels_mut()[c] = above.channels()[c] + sum[c];
            }
        }
    }

    out
}

/// Hack to get around lack of const generics. See comment on `sum_image_pixels`.
pub trait ArrayData {
    /// The type of the data for this array.
    /// e.g. `[T; 1]` for `Luma`, `[T; 3]` for `Rgb`.
    type DataType;

    /// Get the data from this pixel as a constant length array.
    fn data(&self) -> Self::DataType;

    /// Add the elements of two data arrays elementwise.
    fn add(lhs: Self::DataType, other: Self::DataType) -> Self::DataType;

    /// Subtract the elements of two data arrays elementwise.
    fn sub(lhs: Self::DataType, other: Self::DataType) -> Self::DataType;
}

impl<T: Primitive> ArrayData for Luma<T> {
    type DataType = [T; 1];

    fn data(&self) -> Self::DataType {
        [self.channels()[0]]
    }

    fn add(lhs: Self::DataType, rhs: Self::DataType) -> Self::DataType {
        [lhs[0] + rhs[0]]
    }

    fn sub(lhs: Self::DataType, rhs: Self::DataType) -> Self::DataType {
        [lhs[0] - rhs[0]]
    }
}

impl<T> ArrayData for Rgb<T>
where
    Rgb<T>: Pixel<Subpixel = T>,
    T: Primitive,
{
    type DataType = [T; 3];

    fn data(&self) -> Self::DataType {
        [self.channels()[0], self.channels()[1], self.channels()[2]]
    }

    fn add(lhs: Self::DataType, rhs: Self::DataType) -> Self::DataType {
        [lhs[0] + rhs[0], lhs[1] + rhs[1], lhs[2] + rhs[2]]
    }

    fn sub(lhs: Self::DataType, rhs: Self::DataType) -> Self::DataType {
        [lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]]
    }
}

impl<T> ArrayData for Rgba<T>
where
    Rgba<T>: Pixel<Subpixel = T>,
    T: Primitive,
{
    type DataType = [T; 4];

    fn data(&self) -> Self::DataType {
        [
            self.channels()[0],
            self.channels()[1],
            self.channels()[2],
            self.channels()[3],
        ]
    }

    fn add(lhs: Self::DataType, rhs: Self::DataType) -> Self::DataType {
        [
            lhs[0] + rhs[0],
            lhs[1] + rhs[1],
            lhs[2] + rhs[2],
            lhs[3] + rhs[3],
        ]
    }

    fn sub(lhs: Self::DataType, rhs: Self::DataType) -> Self::DataType {
        [
            lhs[0] - rhs[0],
            lhs[1] - rhs[1],
            lhs[2] - rhs[2],
            lhs[3] - rhs[3],
        ]
    }
}

/// Sums the pixels in positions [left, right] * [top, bottom] in F, where `integral_image` is the
/// integral image of F.
///
/// The of `ArrayData` here is due to lack of const generics. This library contains
/// implementations of `ArrayData` for `Luma`, `Rgb` and `Rgba` for any element type `T` that
/// implements `Primitive`. In that case, this function returns `[T; 1]` for an image
/// whose pixels are of type `Luma`, `[T; 3]` for `Rgb` pixels and `[T; 4]` for `Rgba` pixels.
///
/// See the [`integral_image()`] documentation for examples.
pub fn sum_image_pixels<P>(
    integral_image: &Image<P>,
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
) -> P::DataType
where
    P: Pixel + ArrayData + Copy,
{
    // TODO: better type-safety. It's too easy to pass the original image in here by mistake.
    // TODO: it's also hard to see what the four u32s mean at the call site - use a Rect instead.
    let (a, b, c, d) = (
        integral_image.get_pixel(right + 1, bottom + 1).data(),
        integral_image.get_pixel(left, top).data(),
        integral_image.get_pixel(right + 1, top).data(),
        integral_image.get_pixel(left, bottom + 1).data(),
    );
    P::sub(P::sub(P::add(a, b), c), d)
}

/// Computes the variance of [left, right] * [top, bottom] in F, where `integral_image` is the
/// integral image of F and `integral_squared_image` is the integral image of the squares of the
/// pixels in F.
///
/// See the [`integral_image()`] documentation for more information on integral images.
///
///# Examples
/// ```
/// # extern crate image;
/// # #[macro_use]
/// # extern crate imageproc;
/// # fn main() {
/// use std::f64;
/// use imageproc::integral_image::{integral_image, integral_squared_image, variance};
///
/// let image = gray_image!(
///     1, 2, 3;
///     4, 5, 6);
///
/// let integral = integral_image(&image);
/// let integral_squared = integral_squared_image(&image);
///
/// // Compute the variance of the pixels in the right two columns
/// let mean: f64 = (2.0 + 3.0 + 5.0 + 6.0) / 4.0;
/// let var = ((2.0 - mean).powi(2)
///     + (3.0 - mean).powi(2)
///     + (5.0 - mean).powi(2)
///     + (6.0 - mean).powi(2)) / 4.0;
///
/// assert_eq!(variance(&integral, &integral_squared, 1, 0, 2, 1), var);
/// # }
/// ```
pub fn variance(
    integral_image: &Image<Luma<u32>>,
    integral_squared_image: &Image<Luma<u32>>,
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
) -> f64 {
    // TODO: same improvements as for sum_image_pixels, plus check that the given rect is valid.
    let n = (right - left + 1) as f64 * (bottom - top + 1) as f64;
    let sum_sq = sum_image_pixels(integral_squared_image, left, top, right, bottom)[0];
    let sum = f64::from(sum_image_pixels(integral_image, left, top, right, bottom)[0]);
    (f64::from(sum_sq) - sum * sum / n) / n
}

/// Computes the running sum of one row of image, padded
/// at the beginning and end. The padding is by continuity.
/// Takes a reference to buffer so that this can be reused
/// for all rows in an image.
///
/// # Panics
/// - If `buffer.len() < 2 * padding + image.width()`.
/// - If `row >= image.height()`.
/// - If `image.width() == 0`.
///
/// # Examples
/// ```
/// # extern crate image;
/// # #[macro_use]
/// # extern crate imageproc;
/// # fn main() {
/// use imageproc::integral_image::row_running_sum;
///
/// let image = gray_image!(
///     1, 2, 3;
///     4, 5, 6);
///
/// // Buffer has length two greater than image width, hence padding of 1
/// let mut buffer = [0; 5];
/// row_running_sum(&image, 0, &mut buffer, 1);
///
/// // The image is padded by continuity on either side
/// assert_eq!(buffer, [1, 2, 4, 7, 10]);
/// # }
/// ```
pub fn row_running_sum(image: &GrayImage, row: u32, buffer: &mut [u32], padding: u32) {
    // TODO: faster, more formats
    let (width, height) = image.dimensions();
    let (width, padding) = (width as usize, padding as usize);
    assert!(
        buffer.len() >= width + 2 * padding,
        "Buffer length {} is less than {} + 2 * {}",
        buffer.len(),
        width,
        padding
    );
    assert!(row < height, "row out of bounds: {} >= {}", row, height);
    assert!(width > 0, "image is empty");

    let row_data = &(**image)[width * row as usize..][..width];
    let first = row_data[0] as u32;
    let last = row_data[width - 1] as u32;

    let mut sum = 0;

    for b in &mut buffer[..padding] {
        sum += first;
        *b = sum;
    }
    for (b, p) in buffer[padding..].iter_mut().zip(row_data) {
        sum += *p as u32;
        *b = sum;
    }
    for b in &mut buffer[padding + width..] {
        sum += last;
        *b = sum;
    }
}

/// Computes the running sum of one column of image, padded
/// at the top and bottom. The padding is by continuity.
/// Takes a reference to buffer so that this can be reused
/// for all columns in an image.
///
/// # Panics
/// - If `buffer.len() < 2 * padding + image.height()`.
/// - If `column >= image.width()`.
/// - If `image.height() == 0`.
///
/// # Examples
/// ```
/// # extern crate image;
/// # #[macro_use]
/// # extern crate imageproc;
/// # fn main() {
/// use imageproc::integral_image::column_running_sum;
///
/// let image = gray_image!(
///     1, 4;
///     2, 5;
///     3, 6);
///
/// // Buffer has length two greater than image height, hence padding of 1
/// let mut buffer = [0; 5];
/// column_running_sum(&image, 0, &mut buffer, 1);
///
/// // The image is padded by continuity on top and bottom
/// assert_eq!(buffer, [1, 2, 4, 7, 10]);
/// # }
/// ```
pub fn column_running_sum(image: &GrayImage, column: u32, buffer: &mut [u32], padding: u32) {
    // TODO: faster, more formats

    assert!(image.height() > 0, "image is empty");
    assert!(
        // assertion `a`
        column < image.width(),
        "column out of bounds: {} >= {}",
        column,
        image.width()
    );

    let height = usize::try_from(image.height()).unwrap();
    let padding = usize::try_from(padding).unwrap();
    assert!(
        buffer.len() >= height + 2 * padding,
        "Buffer length {} is less than {} + 2 * {}",
        buffer.len(),
        height,
        padding
    );
    let buffer = &mut buffer[..height + 2 * padding];
    let (head, rest) = buffer.split_at_mut(padding);
    let (middle, tail) = rest.split_at_mut(height);
    debug_assert_eq!(padding, head.len());
    debug_assert_eq!(height, middle.len(),);
    debug_assert_eq!(padding, tail.len());

    let first = image.get_pixel(column, 0)[0] as u32;
    let last = image.get_pixel(column, image.height() - 1)[0] as u32;

    let mut sum = 0;
    for b in head {
        sum += first;
        *b = sum;
    }
    for (y, b) in (0..image.height()).zip(middle) {
        // JUSTIFICATION:
        //  Benefit
        //      Using checked indexing here makes this function take 1.53x longer, as measured by bench_column_running_sum
        //  Correctness
        //      column is in bounds due to assertion `a`.
        //      y is in bounds by construction.
        sum += unsafe { image.unsafe_get_pixel(column, y) }[0] as u32;
        *b = sum;
    }
    for b in tail {
        sum += last;
        *b = sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::definitions::Image;
    use image::{GenericImage, Luma};

    #[test]
    fn test_integral_image_gray() {
        let image = gray_image!(
            1, 2, 3;
            4, 5, 6);

        let expected = gray_image!(type: u32,
            0,  0,  0,  0;
            0,  1,  3,  6;
            0,  5, 12, 21);

        assert_pixels_eq!(integral_image::<_, u32>(&image), expected);
    }

    #[test]
    fn test_integral_squared_image_gray() {
        let image = gray_image!(
            1, 2, 3;
            4, 5, 6);

        let expected = gray_image!(type: u32,
            0,  0,  0,  0;
            0,  1,  5, 14;
            0, 17, 46, 91);

        assert_pixels_eq!(integral_squared_image::<_, u32>(&image), expected);
    }

    #[test]
    fn test_integral_image_rgb() {
        let image = rgb_image!(
            [1, 11, 21], [2, 12, 22], [3, 13, 23];
            [4, 14, 24], [5, 15, 25], [6, 16, 26]);

        let expected = rgb_image!(type: u32,
            [0, 0, 0],  [0,  0,  0], [ 0,  0,  0], [ 0,  0,   0];
            [0, 0, 0],  [1, 11, 21], [ 3, 23, 43], [ 6, 36,  66];
            [0, 0, 0],  [5, 25, 45], [12, 52, 92], [21, 81, 141]);

        assert_pixels_eq!(integral_image::<_, u32>(&image), expected);
    }

    #[test]
    fn test_sum_image_pixels() {
        let image = gray_image!(
            1, 2;
            3, 4);

        let integral = integral_image::<_, u32>(&image);

        // Top left
        assert_eq!(sum_image_pixels(&integral, 0, 0, 0, 0)[0], 1);
        // Top row
        assert_eq!(sum_image_pixels(&integral, 0, 0, 1, 0)[0], 3);
        // Left column
        assert_eq!(sum_image_pixels(&integral, 0, 0, 0, 1)[0], 4);
        // Whole image
        assert_eq!(sum_image_pixels(&integral, 0, 0, 1, 1)[0], 10);
        // Top right
        assert_eq!(sum_image_pixels(&integral, 1, 0, 1, 0)[0], 2);
        // Right column
        assert_eq!(sum_image_pixels(&integral, 1, 0, 1, 1)[0], 6);
        // Bottom left
        assert_eq!(sum_image_pixels(&integral, 0, 1, 0, 1)[0], 3);
        // Bottom row
        assert_eq!(sum_image_pixels(&integral, 0, 1, 1, 1)[0], 7);
        // Bottom right
        assert_eq!(sum_image_pixels(&integral, 1, 1, 1, 1)[0], 4);
    }

    #[test]
    fn test_sum_image_pixels_rgb() {
        let image = rgb_image!(
            [1,  2,  3], [ 4,  5,  6];
            [7,  8,  9], [10, 11, 12]);

        let integral = integral_image::<_, u32>(&image);

        // Top left
        assert_eq!(sum_image_pixels(&integral, 0, 0, 0, 0), [1, 2, 3]);
        // Top row
        assert_eq!(sum_image_pixels(&integral, 0, 0, 1, 0), [5, 7, 9]);
        // Left column
        assert_eq!(sum_image_pixels(&integral, 0, 0, 0, 1), [8, 10, 12]);
        // Whole image
        assert_eq!(sum_image_pixels(&integral, 0, 0, 1, 1), [22, 26, 30]);
        // Top right
        assert_eq!(sum_image_pixels(&integral, 1, 0, 1, 0), [4, 5, 6]);
        // Right column
        assert_eq!(sum_image_pixels(&integral, 1, 0, 1, 1), [14, 16, 18]);
        // Bottom left
        assert_eq!(sum_image_pixels(&integral, 0, 1, 0, 1), [7, 8, 9]);
        // Bottom row
        assert_eq!(sum_image_pixels(&integral, 0, 1, 1, 1), [17, 19, 21]);
        // Bottom right
        assert_eq!(sum_image_pixels(&integral, 1, 1, 1, 1), [10, 11, 12]);
    }

    #[test]
    fn test_column_running_sum() {
        let get_column_running_sum = |image: &GrayImage, column, padding| -> Vec<u32> {
            let mut buffer = vec![0u32; (image.height() + 2 * padding) as usize];
            column_running_sum(image, column, &mut buffer, padding);
            buffer
        };

        let padding = 0;
        let img = gray_image!(type: u8,
            1, 2;
            3, 4;
            5, 6
        );
        assert_eq!(get_column_running_sum(&img, 0, padding), [1, 4, 9,]);
        assert_eq!(get_column_running_sum(&img, 1, padding), [2, 6, 12,]);

        let padding = 1;
        assert_eq!(get_column_running_sum(&img, 0, padding), [1, 2, 5, 10, 15]);
        assert_eq!(get_column_running_sum(&img, 1, padding), [2, 4, 8, 14, 20]);
    }

    #[test]
    fn test_integral_image_rgba() {
        let image = rgba_image!(
            [1, 11, 21, 31], [2, 12, 22, 32], [3, 13, 23, 33];
            [4, 14, 24, 34], [5, 15, 25, 35], [6, 16, 26, 36]);

        let expected = rgba_image!(type: u32,
            [0, 0, 0, 0], [0,  0,  0,   0], [ 0,  0,  0,   0], [ 0,  0,   0,   0];
            [0, 0, 0, 0], [1, 11, 21,  31], [ 3, 23, 43,  63], [ 6, 36,  66,  96];
            [0, 0, 0, 0], [5, 25, 45,  65], [12, 52, 92, 132], [21, 81, 141, 201]);

        assert_pixels_eq!(integral_image::<_, u32>(&image), expected);
    }

    #[test]
    fn test_integral_squared_image_rgba() {
        let image = rgba_image!(
            [1, 2, 3, 4], [5, 6, 7, 8];
            [9, 10, 11, 12], [13, 14, 15, 16]);

        // Bottom-right entry of each channel is the sum of squares of that channel.
        let expected = rgba_image!(type: u32,
            [0, 0, 0, 0], [ 0,   0,   0,   0], [  0,   0,   0,   0];
            [0, 0, 0, 0], [ 1,   4,   9,  16], [ 26,  40,  58,  80];
            [0, 0, 0, 0], [82, 104, 130, 160], [276, 336, 404, 480]);

        assert_pixels_eq!(integral_squared_image::<_, u32>(&image), expected);
    }

    #[test]
    fn test_sum_image_pixels_rgba() {
        let image = rgba_image!(
            [1,  2,  3,  4], [ 5,  6,  7,  8];
            [9, 10, 11, 12], [13, 14, 15, 16]);

        let integral = integral_image::<_, u32>(&image);

        // Single pixels
        assert_eq!(sum_image_pixels(&integral, 0, 0, 0, 0), [1, 2, 3, 4]);
        assert_eq!(sum_image_pixels(&integral, 1, 1, 1, 1), [13, 14, 15, 16]);
        // Top row
        assert_eq!(sum_image_pixels(&integral, 0, 0, 1, 0), [6, 8, 10, 12]);
        // Right column
        assert_eq!(sum_image_pixels(&integral, 1, 0, 1, 1), [18, 20, 22, 24]);
        // Whole image
        assert_eq!(sum_image_pixels(&integral, 0, 0, 1, 1), [28, 32, 36, 40]);
    }

    #[test]
    fn test_integral_image_rgba_u64_does_not_overflow_u8() {
        let image = Image::from_pixel(3, 2, image::Rgba([255u8; 4]));
        let integral = integral_image::<_, u64>(&image);
        assert_eq!(sum_image_pixels(&integral, 0, 0, 2, 1), [6 * 255u64; 4]);
    }

    #[test]
    fn test_integral_image_empty() {
        for (width, height) in [(0, 0), (0, 3), (3, 0)] {
            let image = GrayImage::new(width, height);
            let integral = integral_image::<_, u32>(&image);
            assert_eq!(integral.dimensions(), (width + 1, height + 1));
            assert!(integral.pixels().all(|p| p[0] == 0));

            let squared = integral_squared_image::<_, u32>(&image);
            assert_eq!(squared.dimensions(), (width + 1, height + 1));
            assert!(squared.pixels().all(|p| p[0] == 0));
        }
    }

    #[test]
    fn test_variance() {
        let image = gray_image!(
            1, 2, 3;
            4, 5, 6);
        let integral = integral_image::<_, u32>(&image);
        let integral_squared = integral_squared_image::<_, u32>(&image);

        // Single pixel has zero variance
        assert_eq!(variance(&integral, &integral_squared, 1, 1, 1, 1), 0.0);
        // Top row: mean 2, variance (1 + 0 + 1) / 3
        assert_eq!(
            variance(&integral, &integral_squared, 0, 0, 2, 0),
            2.0 / 3.0
        );
        // Left column: mean 2.5, variance (2.25 + 2.25) / 2
        assert_eq!(variance(&integral, &integral_squared, 0, 0, 0, 1), 2.25);
        // Whole image: mean 3.5, variance 17.5 / 6
        assert_eq!(
            variance(&integral, &integral_squared, 0, 0, 2, 1),
            17.5 / 6.0
        );
    }

    #[test]
    fn test_variance_uniform_region_is_zero() {
        let image = GrayImage::from_pixel(4, 3, Luma([200]));
        let integral = integral_image::<_, u32>(&image);
        let integral_squared = integral_squared_image::<_, u32>(&image);
        assert_eq!(variance(&integral, &integral_squared, 0, 0, 3, 2), 0.0);
    }

    #[test]
    #[should_panic(expected = "Buffer length")]
    fn test_row_running_sum_panics_on_short_buffer() {
        let image = gray_image!(1, 2, 3);
        let mut buffer = [0u32; 4];
        row_running_sum(&image, 0, &mut buffer, 1);
    }

    #[test]
    #[should_panic(expected = "row out of bounds")]
    fn test_row_running_sum_panics_on_row_out_of_bounds() {
        let image = gray_image!(1, 2, 3);
        let mut buffer = [0u32; 3];
        row_running_sum(&image, 1, &mut buffer, 0);
    }

    #[test]
    #[should_panic(expected = "image is empty")]
    fn test_row_running_sum_panics_on_empty_image() {
        let image = GrayImage::new(0, 1);
        let mut buffer = [0u32; 2];
        row_running_sum(&image, 0, &mut buffer, 1);
    }

    #[test]
    #[should_panic(expected = "Buffer length")]
    fn test_column_running_sum_panics_on_short_buffer() {
        let image = gray_image!(1; 2; 3);
        let mut buffer = [0u32; 4];
        column_running_sum(&image, 0, &mut buffer, 1);
    }

    #[test]
    #[should_panic(expected = "column out of bounds")]
    fn test_column_running_sum_panics_on_column_out_of_bounds() {
        let image = gray_image!(1; 2; 3);
        let mut buffer = [0u32; 3];
        column_running_sum(&image, 1, &mut buffer, 0);
    }

    #[test]
    #[should_panic(expected = "image is empty")]
    fn test_column_running_sum_panics_on_empty_image() {
        let image = GrayImage::new(1, 0);
        let mut buffer = [0u32; 2];
        column_running_sum(&image, 0, &mut buffer, 1);
    }

    /// Simple implementation of integral_image to validate faster versions against.
    pub fn integral_image_ref<I>(image: &I) -> Image<Luma<u32>>
    where
        I: GenericImage<Pixel = Luma<u8>>,
    {
        let (in_width, in_height) = image.dimensions();
        let (out_width, out_height) = (in_width + 1, in_height + 1);
        let mut out = Image::from_pixel(out_width, out_height, Luma([0u32]));

        for y in 1..out_height {
            for x in 0..out_width {
                let mut sum = 0u32;

                for iy in 0..y {
                    for ix in 0..x {
                        sum += image.get_pixel(ix, iy)[0] as u32;
                    }
                }

                out.put_pixel(x, y, Luma([sum]));
            }
        }

        out
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod proptests {
    use super::tests::integral_image_ref;
    use super::*;
    use crate::proptest_utils::arbitrary_image;
    use image::{Luma, Rgb, Rgba};
    use proptest::prelude::*;
    use std::fmt;

    /// A non-empty image and an inclusive rectangle `(left, top, right, bottom)` inside it.
    fn image_and_rect<P>() -> BoxedStrategy<(Image<P>, u32, u32, u32, u32)>
    where
        P: Pixel<Subpixel = u8> + fmt::Debug + 'static,
    {
        arbitrary_image::<P>(1..10, 1..10)
            .prop_flat_map(|image| {
                let (width, height) = image.dimensions();
                (Just(image), 0..width, 0..height).prop_flat_map(move |(image, left, top)| {
                    (Just(image), Just(left), Just(top), left..width, top..height)
                })
            })
            .boxed()
    }

    /// Per-channel sum (or sum of squares) of the pixels in the inclusive rectangle.
    fn naive_sum<P>(
        image: &Image<P>,
        (left, top, right, bottom): (u32, u32, u32, u32),
        square: bool,
    ) -> Vec<u32>
    where
        P: Pixel<Subpixel = u8>,
    {
        let mut sums = vec![0u32; P::CHANNEL_COUNT as usize];
        for y in top..=bottom {
            for x in left..=right {
                for (s, &c) in sums.iter_mut().zip(image.get_pixel(x, y).channels()) {
                    let c = c as u32;
                    *s += if square { c * c } else { c };
                }
            }
        }
        sums
    }

    proptest! {
        #[test]
        fn proptest_sum_image_pixels_matches_naive_sum(
            (gray, l, t, r, b) in image_and_rect::<Luma<u8>>(),
            (rgb, rl, rt, rr, rb) in image_and_rect::<Rgb<u8>>(),
            (rgba, al, at, ar, ab) in image_and_rect::<Rgba<u8>>(),
        ) {
            let actual = sum_image_pixels(&integral_image::<_, u32>(&gray), l, t, r, b);
            prop_assert_eq!(actual.to_vec(), naive_sum(&gray, (l, t, r, b), false));

            let actual = sum_image_pixels(&integral_image::<_, u32>(&rgb), rl, rt, rr, rb);
            prop_assert_eq!(actual.to_vec(), naive_sum(&rgb, (rl, rt, rr, rb), false));

            let actual = sum_image_pixels(&integral_image::<_, u32>(&rgba), al, at, ar, ab);
            prop_assert_eq!(actual.to_vec(), naive_sum(&rgba, (al, at, ar, ab), false));
        }

        #[test]
        fn proptest_integral_squared_image_matches_naive_sum_of_squares(
            (gray, l, t, r, b) in image_and_rect::<Luma<u8>>(),
            (rgba, al, at, ar, ab) in image_and_rect::<Rgba<u8>>(),
        ) {
            let actual = sum_image_pixels(&integral_squared_image::<_, u32>(&gray), l, t, r, b);
            prop_assert_eq!(actual.to_vec(), naive_sum(&gray, (l, t, r, b), true));

            let actual = sum_image_pixels(&integral_squared_image::<_, u32>(&rgba), al, at, ar, ab);
            prop_assert_eq!(actual.to_vec(), naive_sum(&rgba, (al, at, ar, ab), true));
        }

        #[test]
        fn proptest_variance_matches_two_pass_variance(
            (image, l, t, r, b) in image_and_rect::<Luma<u8>>(),
        ) {
            let integral = integral_image::<_, u32>(&image);
            let integral_squared = integral_squared_image::<_, u32>(&image);
            let actual = variance(&integral, &integral_squared, l, t, r, b);

            let values: Vec<f64> = (t..=b)
                .flat_map(|y| (l..=r).map(move |x| (x, y)))
                .map(|(x, y)| image.get_pixel(x, y)[0] as f64)
                .collect();
            let n = values.len() as f64;
            let mean = values.iter().sum::<f64>() / n;
            let expected = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;

            prop_assert!(
                (actual - expected).abs() <= 1e-9 * expected.max(1.0),
                "actual {} != expected {}", actual, expected
            );
        }

        #[test]
        fn proptest_row_running_sum_matches_transposed_column_running_sum(
            image in arbitrary_image::<Luma<u8>>(1..10, 0..10),
            padding in 0..10u32,
        ) {
            // Row `y` of the image is column `y` of its transpose.
            let transposed = GrayImage::from_fn(image.height(), image.width(), |x, y| {
                *image.get_pixel(y, x)
            });
            let mut actual = vec![0u32; (image.width() + 2 * padding) as usize];
            let mut expected = actual.clone();

            for row in 0..image.height() {
                actual.fill(0);
                expected.fill(0);

                row_running_sum(&image, row, &mut actual, padding);
                column_running_sum_reference(&transposed, row, &mut expected, padding);
                prop_assert_eq!(&actual, &expected);
            }
        }

        #[test]
        fn test_integral_image_matches_reference_implementation(image in arbitrary_image::<Luma<u8>>(0..10, 0..10)) {
            let expected = integral_image_ref(&image);
            let actual = integral_image(&image);

            prop_assert_eq!(expected, actual);
        }

        #[test]
        fn proptest_column_running_sum(
            image in arbitrary_image::<Luma<u8>>(0..10, 1..10),
            padding in 0..10u32,
        ) {
            prop_assert!(image.height() > 0);
            let mut actual = vec![0u32; (image.height() + 2 * padding) as usize];
            let mut expected = actual.clone();

            for col in 0..image.width() {
                actual.fill(0);
                expected.fill(0);

                column_running_sum(&image, col, &mut actual, padding);
                column_running_sum_reference(&image, col, &mut expected, padding);
                prop_assert_eq!(&actual, &expected);
            }
        }
    }

    pub fn column_running_sum_reference(
        image: &GrayImage,
        column: u32,
        buffer: &mut [u32],
        padding: u32,
    ) {
        let (width, height) = image.dimensions();
        assert!(
            buffer.len() >= height as usize + 2 * padding as usize,
            "Buffer length {} is less than {} + 2 * {}",
            buffer.len(),
            height,
            padding
        );
        assert!(
            column < width,
            "column out of bounds: {} >= {}",
            column,
            width
        );
        assert!(height > 0, "image is empty");

        let first = image.get_pixel(column, 0)[0] as u32;
        let last = image.get_pixel(column, height - 1)[0] as u32;

        let mut sum = 0;
        for b in &mut buffer[..padding as usize] {
            sum += first;
            *b = sum;
        }
        for y in 0..height {
            sum += image.get_pixel(column, y)[0] as u32;
            buffer[y as usize + padding as usize] = sum;
        }
        for b in &mut buffer[padding as usize + height as usize..] {
            sum += last;
            *b = sum;
        }
    }
}

#[cfg(not(miri))]
#[cfg(test)]
mod benches {
    use super::*;
    use crate::utils::{gray_bench_image, rgb_bench_image};
    use ::test;

    #[bench]
    fn bench_integral_image_gray(b: &mut test::Bencher) {
        let image = gray_bench_image(500, 500);
        b.iter(|| {
            let integral = integral_image::<_, u32>(&image);
            test::black_box(integral);
        });
    }

    #[bench]
    fn bench_integral_image_rgb(b: &mut test::Bencher) {
        let image = rgb_bench_image(500, 500);
        b.iter(|| {
            let integral = integral_image::<_, u32>(&image);
            test::black_box(integral);
        });
    }
    #[bench]
    fn bench_row_running_sum(b: &mut test::Bencher) {
        let image = gray_bench_image(1000, 1);
        let mut buffer = [0; 1010];
        b.iter(|| {
            row_running_sum(&image, 0, &mut buffer, 5);
        });
    }

    #[bench]
    fn bench_column_running_sum(b: &mut test::Bencher) {
        let image = gray_bench_image(100, 1000);
        let mut buffer = [0; 1010];
        b.iter(|| {
            column_running_sum(&image, 0, &mut buffer, 5);
        });
    }
}
