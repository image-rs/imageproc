//! Computational geometry functions, for example finding convex hulls.

use crate::point::{Line, Point, Rotation, distance};
use num::{NumCast, cast};
use std::cmp::Ordering;
use std::f64::{self, consts::PI};

/// Computes the length of an arc. If `closed` is set to `true` then the distance
/// between the last and the first point is included in the total length.
pub fn arc_length<T>(arc: &[Point<T>], closed: bool) -> f64
where
    T: NumCast + Copy,
{
    let mut length = arc.windows(2).map(|pts| distance(pts[0], pts[1])).sum();

    if arc.len() > 1 && closed {
        length += distance(arc[0], arc[arc.len() - 1]);
    }

    length
}

/// Approximates a polygon using the [Douglas–Peucker algorithm].
///
/// [Douglas–Peucker algorithm]: https://en.wikipedia.org/wiki/Ramer-Douglas-Peucker_algorithm
pub fn approximate_polygon_dp<T>(curve: &[Point<T>], epsilon: f64, closed: bool) -> Vec<Point<T>>
where
    T: NumCast + Copy,
{
    if epsilon <= 0.0 {
        panic!("epsilon must be greater than 0.0");
    }

    // Find the point with the maximum distance
    let mut dmax = 0.0;
    let mut index = 0;
    let end = curve.len() - 1;
    let line = Line::from_points(curve[0].to_f64(), curve[end].to_f64());
    for (i, point) in curve.iter().enumerate().skip(1) {
        let d = line.distance_from_point(point.to_f64());
        if d > dmax {
            index = i;
            dmax = d;
        }
    }

    // If max distance is greater than epsilon, recursively simplify
    let mut res = if dmax > epsilon {
        // Recursive call
        let mut partial1 = approximate_polygon_dp(&curve[0..=index], epsilon, false);
        let partial2 = approximate_polygon_dp(&curve[index..=end], epsilon, false);

        // Build the result list
        partial1.pop();
        partial1.extend(partial2);
        partial1
    } else {
        vec![curve[0], curve[end]]
    };

    if closed {
        res.pop();
    }

    res
}

/// Calculates the area of the contour using the [shoelace formula].
/// The returned value is always non-negative.
///
/// [shoelace formula]: https://en.wikipedia.org/wiki/Shoelace_formula
pub fn contour_area<T>(points: &[Point<T>]) -> f64
where
    T: NumCast + Copy,
{
    oriented_contour_area(points).abs()
}

/// Calculates the oriented area of the contour using the [shoelace formula].
/// The returned value may be negative depending on the contour orientation (clockwise or counter-clockwise).
///
/// [shoelace formula]: https://en.wikipedia.org/wiki/Shoelace_formula
pub fn oriented_contour_area<T>(points: &[Point<T>]) -> f64
where
    T: NumCast + Copy,
{
    if points.len() < 3 {
        return 0.0;
    }
    let mut prev = points.last().unwrap().to_f64();
    0.5 * points.iter().map(|p| p.to_f64()).fold(0.0, |mut accum, p| {
        accum += prev.x * p.y - prev.y * p.x;
        prev = p;
        accum
    })
}

/// Finds the rectangle of least area that includes all input points. This rectangle need not be axis-aligned.
///
/// The returned points are the [top left, top right, bottom right, bottom left] points of this rectangle.
pub fn min_area_rect<T>(points: &[Point<T>]) -> [Point<T>; 4]
where
    T: NumCast + Copy + PartialOrd,
{
    let hull = convex_hull(points);
    match hull.len() {
        0 => panic!("no points are defined"),
        1 => [hull[0]; 4],
        2 => [hull[0], hull[1], hull[1], hull[0]],
        _ => rotating_calipers(&hull),
    }
}

/// An implementation of [rotating calipers] used for determining the
/// bounding rectangle with the smallest area.
///
/// [rotating calipers]: https://en.wikipedia.org/wiki/Rotating_calipers
fn rotating_calipers<T>(points: &[Point<T>]) -> [Point<T>; 4]
where
    T: NumCast + Copy,
{
    let mut edge_angles: Vec<f64> = points
        .windows(2)
        .map(|e| {
            let edge = e[1].to_f64() - e[0].to_f64();
            ((edge.y.atan2(edge.x) + PI) % (PI / 2.)).abs()
        })
        .collect();

    edge_angles.dedup();

    let mut min_area = f64::MAX;
    let mut res = [Point::new(0.0, 0.0); 4];
    for angle in edge_angles {
        let rotation = Rotation::new(angle);
        let rotated_points = points.iter().map(|p| p.to_f64().rotate(rotation));

        let (min_x, max_x, min_y, max_y) =
            rotated_points.fold((f64::MAX, f64::MIN, f64::MAX, f64::MIN), |acc, p| {
                (
                    acc.0.min(p.x),
                    acc.1.max(p.x),
                    acc.2.min(p.y),
                    acc.3.max(p.y),
                )
            });

        let area = (max_x - min_x) * (max_y - min_y);
        if area < min_area {
            min_area = area;
            res[0] = Point::new(max_x, min_y).invert_rotation(rotation);
            res[1] = Point::new(min_x, min_y).invert_rotation(rotation);
            res[2] = Point::new(min_x, max_y).invert_rotation(rotation);
            res[3] = Point::new(max_x, max_y).invert_rotation(rotation);
        }
    }

    res.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap());

    let i1 = if res[1].y > res[0].y { 0 } else { 1 };
    let i2 = if res[3].y > res[2].y { 2 } else { 3 };
    let i3 = if res[3].y > res[2].y { 3 } else { 2 };
    let i4 = if res[1].y > res[0].y { 1 } else { 0 };

    [
        Point::new(
            cast(res[i1].x.floor()).unwrap(),
            cast(res[i1].y.floor()).unwrap(),
        ),
        Point::new(
            cast(res[i2].x.ceil()).unwrap(),
            cast(res[i2].y.floor()).unwrap(),
        ),
        Point::new(
            cast(res[i3].x.ceil()).unwrap(),
            cast(res[i3].y.ceil()).unwrap(),
        ),
        Point::new(
            cast(res[i4].x.floor()).unwrap(),
            cast(res[i4].y.ceil()).unwrap(),
        ),
    ]
}

/// Finds the convex hull of a set of points, using the [Graham scan algorithm].
///
/// [Graham scan algorithm]: https://en.wikipedia.org/wiki/Graham_scan
pub fn convex_hull<T>(points: impl Into<Vec<Point<T>>>) -> Vec<Point<T>>
where
    T: NumCast + Copy + PartialOrd,
{
    let mut points = points.into();
    if points.is_empty() {
        return vec![];
    }
    let mut start_point_pos = 0;
    let mut start_point = points[0];
    for (i, &point) in points.iter().enumerate().skip(1) {
        if point.y < start_point.y || point.y == start_point.y && point.x < start_point.x {
            start_point_pos = i;
            start_point = point;
        }
    }
    points.swap_remove(start_point_pos);
    points.retain(|p| *p != start_point);
    points.sort_by(|a, b| match orientation(start_point, *a, *b) {
        Orientation::Collinear => distance(start_point, *a).total_cmp(&distance(start_point, *b)),
        Orientation::Clockwise => Ordering::Greater,
        Orientation::CounterClockwise => Ordering::Less,
    });

    let mut stack = vec![start_point];
    for p in points {
        while stack.len() > 1
            && orientation(stack[stack.len() - 2], stack[stack.len() - 1], p)
                != Orientation::CounterClockwise
        {
            stack.pop();
        }
        stack.push(p);
    }
    stack
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Orientation {
    Collinear,
    Clockwise,
    CounterClockwise,
}

/// Determines whether p -> q -> r is a left turn, a right turn, or the points are collinear.
fn orientation<T: NumCast>(p: Point<T>, q: Point<T>, r: Point<T>) -> Orientation {
    // Keep fractional coordinates and avoid overflowing integer products.
    let p = p.to_f64();
    let q = q.to_f64() - p;
    let r = r.to_f64() - p;
    // Recover the rounding error of the second product. With nearly parallel
    // vectors the two rounded products can be equal even for distinct turns.
    let yx = q.y * r.x;
    let error = q.y.mul_add(r.x, -yx);
    let cross = q.x.mul_add(r.y, -yx) - error;
    if cross > 0.0 {
        Orientation::CounterClockwise
    } else if cross < 0.0 {
        Orientation::Clockwise
    } else {
        Orientation::Collinear
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point::Point;

    #[cfg_attr(miri, ignore = "assert_eq fails")]
    #[test]
    fn test_arc_length() {
        assert_eq!(arc_length::<f64>(&[], false), 0.0);
        assert_eq!(arc_length(&[Point::new(1.0, 1.0)], false), 0.0);
        assert_eq!(
            arc_length(&[Point::new(1.0, 1.0), Point::new(4.0, 5.0)], false),
            5.0
        );
        assert_eq!(
            arc_length(
                &[
                    Point::new(1.0, 1.0),
                    Point::new(4.0, 5.0),
                    Point::new(9.0, 17.0)
                ],
                false
            ),
            18.0
        );
        assert_eq!(
            arc_length(
                &[
                    Point::new(1.0, 1.0),
                    Point::new(4.0, 5.0),
                    Point::new(9.0, 17.0)
                ],
                true
            ),
            18.0 + (8f64.powf(2.0) + 16f64.powf(2.0)).sqrt()
        );
    }

    #[test]
    fn closed_two_point_arc_includes_the_return_segment() {
        let a = Point::new(1, 1);
        let b = Point::new(4, 5);
        assert_eq!(arc_length(&[a, b], true), arc_length(&[a, b, a], false));
        assert_eq!(arc_length(&[a], true), 0.0);
        assert_eq!(arc_length::<i32>(&[], true), 0.0);
    }

    #[test]
    fn convex_hull_points() {
        let star = vec![
            Point::new(100, 20),
            Point::new(90, 35),
            Point::new(60, 25),
            Point::new(90, 40),
            Point::new(80, 55),
            Point::new(101, 50),
            Point::new(130, 60),
            Point::new(115, 45),
            Point::new(140, 30),
            Point::new(120, 35),
        ];
        let points = convex_hull(star);
        assert_eq!(
            points,
            [
                Point::new(100, 20),
                Point::new(140, 30),
                Point::new(130, 60),
                Point::new(80, 55),
                Point::new(60, 25)
            ]
        );
    }

    #[test]
    fn convex_hull_preserves_fractional_turns() {
        let a = Point::new(0.25, 0.25);
        let b = Point::new(0.75, 0.25);
        let c = Point::new(0.75, 0.75);
        let d = Point::new(0.25, 0.75);
        let points = [c, a, Point::new(0.5, 0.5), b, d];
        assert_eq!(convex_hull(points), [a, b, c, d]);
    }

    #[test]
    fn convex_hull_large_integer_turns() {
        let a = Point::new(0, 0);
        let b = Point::new(50_000, 0);
        let c = Point::new(0, 50_000);
        assert_eq!(convex_hull([c, b, a]), [a, b, c]);
    }

    #[test]
    fn convex_hull_nearly_parallel_edges() {
        // The cross product is one, but both products round to 1e18 in f64.
        let a = Point::new(0, 0);
        let b = Point::new(1_000_000_000, 999_999_999);
        let c = Point::new(1_000_000_001, 1_000_000_000);
        assert_eq!(convex_hull([a, b, c]), [a, b, c]);
    }

    #[test]
    fn convex_hull_repeated_points() {
        let p = Point::new(1, 2);
        assert_eq!(convex_hull([p, p, p]), [p]);
    }

    #[test]
    fn convex_hull_points_empty_vec() {
        let points = convex_hull::<i32>(&[]);
        assert_eq!(points, []);
    }

    #[test]
    fn convex_hull_points_with_negative_values() {
        let star = vec![
            Point::new(100, -20),
            Point::new(90, 5),
            Point::new(60, -15),
            Point::new(90, 0),
            Point::new(80, 15),
            Point::new(101, 10),
            Point::new(130, 20),
            Point::new(115, 5),
            Point::new(140, -10),
            Point::new(120, -5),
        ];
        let points = convex_hull(star);
        assert_eq!(
            points,
            [
                Point::new(100, -20),
                Point::new(140, -10),
                Point::new(130, 20),
                Point::new(80, 15),
                Point::new(60, -15)
            ]
        );
    }

    #[test]
    fn test_min_area() {
        assert_eq!(
            min_area_rect(&[
                Point::new(100, 20),
                Point::new(140, 30),
                Point::new(130, 60),
                Point::new(80, 55),
                Point::new(60, 25)
            ]),
            [
                Point::new(60, 16),
                Point::new(141, 24),
                Point::new(137, 61),
                Point::new(57, 53)
            ]
        )
    }

    #[test]
    fn test_min_area_f32() {
        assert_eq!(
            min_area_rect(&[
                Point::new(100., 20.),
                Point::new(140., 30.),
                Point::new(130., 60.),
                Point::new(80., 55.),
                Point::new(60., 25.)
            ]),
            [
                Point::new(60., 16.),
                Point::new(141., 24.),
                Point::new(137., 61.),
                Point::new(57., 53.)
            ]
        )
    }

    #[test]
    fn test_contour_area() {
        let points = [
            Point::new(3, 4),
            Point::new(5, 11),
            Point::new(12, 8),
            Point::new(9, 5),
            Point::new(5, 6),
        ];
        let oriented_area = oriented_contour_area(&points);
        assert_eq!(oriented_area, -30.0);
        let area = contour_area(&points);
        assert_eq!(area, 30.0);

        let rect = vec![
            Point::new(1, 1),
            Point::new(1, 2),
            Point::new(1, 3),
            Point::new(1, 4),
            Point::new(2, 4),
            Point::new(3, 4),
            Point::new(3, 3),
            Point::new(3, 2),
            Point::new(3, 1),
            Point::new(2, 1),
        ];
        let oriented_area = oriented_contour_area(&rect);
        assert_eq!(oriented_area, -6.0);
        let area = contour_area(&rect);
        assert_eq!(area, 6.0);
    }
}
