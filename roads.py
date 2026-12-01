"""Road network reasoning: flooded-road blocking and accessible routing."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from shapely.geometry import LineString, shape
from shapely.geometry.base import BaseGeometry

from .georeferencing import haversine_distance_m


@dataclass(frozen=True)
class Route:
    distance_m: float
    path_lonlat: list[tuple[float, float]]


class RoadNetwork:
    """Wraps a networkx graph whose nodes carry `x` (longitude) and `y` (latitude)
    and whose edges carry `length` (metres) - the format produced by OSMnx."""

    def __init__(self, graph: nx.Graph) -> None:
        self._graph = nx.Graph(graph)  # undirected copy, so we never mutate the caller's graph
        self._node_ids = list(self._graph.nodes)
        self._node_lat = np.array([self._graph.nodes[n]["y"] for n in self._node_ids])
        self._node_lon = np.array([self._graph.nodes[n]["x"] for n in self._node_ids])

    @classmethod
    def from_openstreetmap(cls, latitude_deg: float, longitude_deg: float, radius_m: int = 2500) -> RoadNetwork:
        """Download the drivable road graph around a point (needs `pip install osmnx`)."""
        import osmnx

        return cls(osmnx.graph_from_point((latitude_deg, longitude_deg), dist=radius_m, network_type="drive"))

    def block_flooded_roads(self, flood_polygons: list[BaseGeometry]) -> int:
        """Remove every road segment that intersects a flood polygon. Returns segments removed."""
        blocked = []
        for u, v in self._graph.edges:
            segment = LineString([(self._graph.nodes[u]["x"], self._graph.nodes[u]["y"]),
                                  (self._graph.nodes[v]["x"], self._graph.nodes[v]["y"])])
            if any(polygon.intersects(segment) for polygon in flood_polygons):
                blocked.append((u, v))
        self._graph.remove_edges_from(blocked)
        return len(blocked)

    def _nearest_node(self, latitude_deg: float, longitude_deg: float):
        metres_per_degree_lon = 111_320.0 * np.cos(np.radians(latitude_deg))
        squared = ((self._node_lat - latitude_deg) * 110_574.0) ** 2 + \
                  ((self._node_lon - longitude_deg) * metres_per_degree_lon) ** 2
        return self._node_ids[int(np.argmin(squared))]

    def shortest_route(self, origin: tuple[float, float], destination: tuple[float, float]) -> Route | None:
        """Shortest drivable route between two (lat, lon) points, or None if cut off."""
        if not self._node_ids:
            return None
        source, target = self._nearest_node(*origin), self._nearest_node(*destination)
        try:
            nodes = nx.shortest_path(self._graph, source, target, weight="length")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        length_m = sum(self._graph.edges[a, b].get("length", 0.0) for a, b in zip(nodes, nodes[1:], strict=False))
        path = [(self._graph.nodes[n]["x"], self._graph.nodes[n]["y"]) for n in nodes]
        return Route(distance_m=float(length_m), path_lonlat=path)


def load_flood_polygons(geojson: dict) -> list[BaseGeometry]:
    """Parse polygon geometries from a GeoJSON FeatureCollection (lon/lat)."""
    return [shape(feature["geometry"]) for feature in geojson.get("features", [])
            if feature.get("geometry", {}).get("type") in ("Polygon", "MultiPolygon")]


def straight_line_distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Return great-circle distance in metres between two (lat, lon) points."""
    return haversine_distance_m(a[0], a[1], b[0], b[1])
