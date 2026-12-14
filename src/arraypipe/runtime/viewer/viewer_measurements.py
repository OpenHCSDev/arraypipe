"""Bounded, read-only measurements of independently specified native geometry.

Pixel centres use source-native (y,x) coordinates. World geometry is the actual
viewer data_to_world transform, not a claim of verified physical calibration.
"""
from __future__ import annotations


from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, floor, hypot, isfinite, pi, sqrt

import numpy as np
from arraypipe.runtime.viewer.viewer_controls import (
    ViewerPolylineControlOptions,
    ViewerRegionControlOptions,
)
from arraypipe.runtime.viewer.viewer_measurement_controls import (
    VerticesYX,
    ViewerIntensityStatistics,
    ViewerPolygonGeometry,
    ViewerPolylineMeasurement,
    ViewerRasterRegionGeometry,
    ViewerRegionMeasurement,
)
from skimage.measure import grid_points_in_poly, profile_line, regionprops



def _is_finite_positive(value: float) -> bool:
    return isfinite(value) and value > 0


@dataclass(frozen=True, slots=True)
class NativeMeasurementWindow:
    """A validated bounded source window; slicing/allocations happen afterwards."""

    y0: int
    x0: int
    y1: int
    x1: int

    @property
    def pixels(self) -> int:
        return (self.y1 - self.y0) * (self.x1 - self.x0)

    @classmethod
    def for_vertices(
        cls,
        vertices: VerticesYX,
        origin: tuple[int, int],
        shape: tuple[int, int],
        max_pixels: int,
    ) -> NativeMeasurementWindow:
        lower = tuple(min(v[a] for v in vertices) for a in range(2))
        upper = tuple(max(v[a] for v in vertices) for a in range(2))
        for axis in range(2):
            if (
                lower[axis] < origin[axis]
                or upper[axis] > origin[axis] + shape[axis] - 1
            ):
                raise ValueError(
                    "Measurement geometry is outside real source pixels (padding/out-of-bounds)."
                )
        window = cls(
            floor(lower[0]) - origin[0],
            floor(lower[1]) - origin[1],
            ceil(upper[0]) - origin[0] + 1,
            ceil(upper[1]) - origin[1] + 1,
        )
        if window.pixels > max_pixels:
            raise ValueError(
                "Measurement window exceeds max_pixels before reading/interpolating pixels."
            )
        return window

    def read(self, data: np.ndarray) -> np.ndarray:
        pixels = data[self.y0 : self.y1, self.x0 : self.x1]
        if not np.isfinite(pixels).all():
            raise ValueError("Measurement source window contains nonfinite pixels.")
        return pixels.astype(np.float64, copy=True)

    def masks_overlap(
        self,
        mask: np.ndarray,
        other: NativeMeasurementWindow,
        other_mask: np.ndarray,
    ) -> bool:
        """Whether two rasterized masks share at least one pixel in source coordinates."""
        y0, x0 = max(self.y0, other.y0), max(self.x0, other.x0)
        y1, x1 = min(self.y1, other.y1), min(self.x1, other.x1)
        if y0 >= y1 or x0 >= x1:
            return False
        return bool(
            np.any(
                mask[y0 - self.y0 : y1 - self.y0, x0 - self.x0 : x1 - self.x0]
                & other_mask[
                    y0 - other.y0 : y1 - other.y0, x0 - other.x0 : x1 - other.x0
                ]
            )
        )


@dataclass(frozen=True, slots=True)
class _MeasuredVertices:
    """Geometry and world-coordinate projection bound to one vertex sequence."""

    vertices: tuple[tuple[float, ...], ...]

    def world_vertices(
        self, data_to_world: Callable[[tuple[float, float]], tuple[float, ...]]
    ) -> _MeasuredVertices:
        result = tuple(
            tuple(float(v) for v in data_to_world(point)) for point in self.vertices
        )
        if any(not all(isfinite(v) for v in point) for point in result):
            raise ValueError("Measurement native world transform is nonfinite.")
        return _MeasuredVertices(result)

    def lengths(self) -> tuple[float, ...]:
        return tuple(
            hypot(*(b - a for a, b in zip(start, end, strict=True)))
            for start, end in zip(self.vertices, self.vertices[1:])
        )

    def polygon_geometry(self) -> ViewerPolygonGeometry:
        vertices = self.vertices
        if len(set(vertices)) != len(vertices):
            raise ValueError("Polygon vertices must be distinct (closure is implicit).")
        # Simple polygons only: reject intersecting/touching non-adjacent edges.
        edges = tuple(zip(vertices, (*vertices[1:], vertices[0])))

        def cross(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        def on(a, b, c):
            return cross(a, b, c) == 0 and all(
                min(x, y) <= z <= max(x, y) for x, y, z in zip(a, b, c)
            )

        for i, (a, b) in enumerate(edges):
            for j, (c, d) in enumerate(edges):
                if j <= i + 1 or (i == 0 and j == len(edges) - 1):
                    continue
                if (
                    cross(a, b, c) * cross(a, b, d) < 0
                    and cross(c, d, a) * cross(c, d, b) < 0
                ) or any((on(a, b, c), on(a, b, d), on(c, d, a), on(c, d, b))):
                    raise ValueError(
                        "Region polygon must be simple and non-self-intersecting."
                    )
        area = abs(sum(a[1] * b[0] - b[1] * a[0] for a, b in edges)) / 2
        perimeter = sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in edges)
        bbox_area = (max(v[0] for v in vertices) - min(v[0] for v in vertices)) * (
            max(v[1] for v in vertices) - min(v[1] for v in vertices)
        )
        if not (_is_finite_positive(area) and _is_finite_positive(perimeter)):
            raise ValueError(
                "Region polygon must have finite positive area and perimeter."
            )
        return ViewerPolygonGeometry(
            area, perimeter, area / bbox_area, 4 * pi * area / perimeter**2
        )


@dataclass(frozen=True, slots=True)
class NativeImageMeasurement:
    """One accepted original 2D payload plus native transform; never display padding."""

    data: np.ndarray
    origin_yx: tuple[int, int]
    data_to_world: Callable[[tuple[float, float]], tuple[float, ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray) or self.data.ndim != 2:
            raise ValueError(
                "Feature measurement requires one scalar native 2D image plane."
            )
        if self.data.dtype.kind not in "biuf":
            raise TypeError("Feature measurement requires real numeric pixels.")
        if len(self.origin_yx) != 2 or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0
            for v in self.origin_yx
        ):
            raise ValueError(
                "Measurement source origin must be two nonnegative integer indices."
            )
        if min(self.data.shape) <= 0:
            raise ValueError("Measurement requires nonempty source pixels.")

    def polyline(
        self, request: ViewerPolylineControlOptions
    ) -> ViewerPolylineMeasurement:
        vertices = request.vertices_yx
        measured_vertices = _MeasuredVertices(vertices)
        lengths = measured_vertices.lengths()
        if any(length == 0 or not isfinite(length) for length in lengths):
            raise ValueError("Polyline segments must have finite nonzero length.")
        counts = tuple(ceil(length + 1) for length in lengths)
        if (
            sum(counts) - len(counts) + 1 > request.max_samples
            or sum(counts) * request.line_width > 131072
        ):
            raise ValueError(
                "Polyline exceeds sample/work budget before interpolation."
            )
        windows = []
        for start, end, length in zip(
            vertices[:-1], vertices[1:], lengths, strict=True
        ):
            half = (request.line_width - 1) / 2
            normal = (
                -(end[1] - start[1]) * half / length,
                (end[0] - start[0]) * half / length,
            )
            corners = tuple(
                (v[0] + sign * normal[0], v[1] + sign * normal[1])
                for v in (start, end)
                for sign in (-1, 1)
            )
            windows.append(
                NativeMeasurementWindow.for_vertices(
                    corners, self.origin_yx, self.data.shape, request.max_pixels
                )
            )
        if sum(w.pixels for w in windows) > request.max_pixels:
            raise ValueError(
                "Polyline total source-window budget exceeded before reading pixels."
            )
        world_measured = measured_vertices.world_vertices(self.data_to_world)
        world = world_measured.vertices
        world_lengths = world_measured.lengths()
        if any(
            length <= 0 or not isfinite(length) for length in world_lengths
        ) or not isfinite(sum(world_lengths)):
            raise ValueError("Native transform collapses or overflows the polyline.")
        profiles, data_distances, world_distances = [], [], []
        data_offset = world_offset = 0.0
        for i, (start, end, length, world_length, window) in enumerate(
            zip(
                vertices[:-1],
                vertices[1:],
                lengths,
                world_lengths,
                windows,
                strict=True,
            )
        ):
            pixels = window.read(self.data)
            local = tuple(
                (
                    v[0] - self.origin_yx[0] - window.y0,
                    v[1] - self.origin_yx[1] - window.x0,
                )
                for v in (start, end)
            )
            profile = profile_line(
                pixels,
                *local,
                linewidth=request.line_width,
                order=request.interpolation_order,
                mode="constant",
                cval=0.0,
                reduce_func=np.mean,
            )
            if len(profile) != counts[i] or not np.isfinite(profile).all():
                raise ValueError(
                    "Profile interpolation did not retain the accepted finite source support."
                )
            drop = 0 if i == 0 else 1
            profiles.extend(float(v) for v in profile[drop:])
            data_distances.extend(
                float(v)
                for v in (data_offset + np.linspace(0, length, counts[i]))[drop:]
            )
            world_distances.extend(
                float(v)
                for v in (world_offset + np.linspace(0, world_length, counts[i]))[drop:]
            )
            data_offset += length
            world_offset += world_length
        return ViewerPolylineMeasurement(
            vertices_yx=vertices,
            world_vertices=world,
            data_length=sum(lengths),
            data_chord_length=hypot(*(b - a for a, b in zip(vertices[0], vertices[-1]))),
            world_length=sum(world_lengths),
            world_chord_length=hypot(*(b - a for a, b in zip(world[0], world[-1]))),
            profile_distance_data=tuple(data_distances),
            profile_distance_world=tuple(world_distances),
            profile_values=tuple(profiles),
            statistics=ViewerIntensityStatistics.from_pixels(np.asarray(profiles)),
            line_width=request.line_width,
            interpolation_order=request.interpolation_order,
        )

    def region(self, request: ViewerRegionControlOptions) -> ViewerRegionMeasurement:
        polygons = (
            request.for_request_region()
        )
        geometries = tuple(_MeasuredVertices(v).polygon_geometry() for v in polygons)
        windows = tuple(
            NativeMeasurementWindow.for_vertices(
                v, self.origin_yx, self.data.shape, request.max_pixels
            )
            for v in polygons
        )
        if (
            sum(w.pixels for w in windows) > request.max_pixels
            or sum(w.pixels * len(v) for w, v in zip(windows, polygons)) > 1048576
        ):
            raise ValueError(
                "Region total pixel/work budget exceeded before rasterization."
            )
        world = _MeasuredVertices(request.vertices_yx).world_vertices(
            self.data_to_world
        ).vertices
        basis = _MeasuredVertices(
            ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        ).world_vertices(self.data_to_world).vertices
        y = np.subtract(basis[1], basis[0])
        x = np.subtract(basis[2], basis[0])
        determinant = float(np.dot(y, y) * np.dot(x, x) - np.dot(y, x) ** 2)
        if not _is_finite_positive(determinant):
            raise ValueError("Native transform collapses the region plane.")
        world_area = geometries[0].area * sqrt(determinant)
        world_perimeter = sum(_MeasuredVertices((*world, world[0])).lengths())
        if not (_is_finite_positive(world_area) and _is_finite_positive(world_perimeter)):
            raise ValueError("Native transform overflows the region geometry.")
        samples = []
        for vertices, window in zip(polygons, windows):
            local = (
                np.asarray(vertices)
                - np.asarray(self.origin_yx)
                - [window.y0, window.x0]
            )
            mask = grid_points_in_poly(
                (window.y1 - window.y0, window.x1 - window.x0), local
            )
            pixels = window.read(self.data)
            statistics = ViewerIntensityStatistics.from_pixels(pixels[mask])
            samples.append((mask, pixels, statistics))
        if len(samples) == 2 and windows[0].masks_overlap(
            samples[0][0], windows[1], samples[1][0]
        ):
            raise ValueError(
                "Foreground and independently specified background pixels overlap."
            )
        mask, pixels, statistics = samples[0]
        region = regionprops(mask.astype(np.uint8), cache=False)[0]
        a = windows[0]
        perimeter = float(region.perimeter)
        raster = ViewerRasterRegionGeometry(
            int(region.area),
            (
                region.bbox[0] + a.y0 + self.origin_yx[0],
                region.bbox[1] + a.x0 + self.origin_yx[1],
                region.bbox[2] + a.y0 + self.origin_yx[0],
                region.bbox[3] + a.x0 + self.origin_yx[1],
            ),
            (
                region.centroid[0] + a.y0 + self.origin_yx[0],
                region.centroid[1] + a.x0 + self.origin_yx[1],
            ),
            float(region.extent),
            perimeter,
            4 * pi * region.area / perimeter**2 if perimeter > 0 else None,
            float(region.eccentricity),
        )
        background = samples[1][2] if len(samples) == 2 else None
        threshold = request.support_threshold
        if threshold is None and background is not None:
            threshold = (
                background.mean
                + request.background_sigma * background.standard_deviation
            )
        if threshold is not None and not isfinite(threshold):
            raise ValueError("Background support threshold overflowed.")
        support_count = (
            int(np.count_nonzero(pixels[mask] > threshold))
            if threshold is not None
            else None
        )
        return ViewerRegionMeasurement(
            vertices_yx=request.vertices_yx,
            world_vertices=world,
            polygon=geometries[0],
            world_area=world_area,
            world_perimeter=world_perimeter,
            world_roundness=4 * pi * world_area / world_perimeter**2,
            raster=raster,
            statistics=statistics,
            background_vertices_yx=request.background_vertices_yx,
            background_statistics=background,
            support_threshold=threshold,
            support_count=support_count,
            support_fraction=(
                support_count / statistics.count if support_count is not None else None
            ),
            foreground_minus_background_mean=(
                statistics.mean - background.mean if background is not None else None
            ),
            background_sigma=request.background_sigma,
        )
