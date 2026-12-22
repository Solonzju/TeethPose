"""Triangle mesh sampling and rigid transforms for the Teeth3DS OBJ files."""
import re
from pathlib import Path

import numpy as np

FACE_ATTRIBUTES = re.compile(rb"/[^\s]*")
STL_TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)),
                        ("attributes", "<u2")])


def read_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_bytes().splitlines():
        if line.startswith(b"v "):
            vertices.append(b" ".join(line.split(None, 4)[1:4]))
        elif line.startswith(b"f "):
            faces.append(line[2:])
    xyz = np.fromstring(b" ".join(vertices), sep=" ", dtype=np.float64)
    indices = np.fromstring(FACE_ATTRIBUTES.sub(b"", b" ".join(faces)), sep=" ", dtype=np.int32)
    if xyz.size != 3 * len(vertices) or indices.size != 3 * len(faces):
        raise ValueError(f"Expected an OBJ with XYZ and triangular faces: {path}")
    if not len(vertices) or not len(faces) or indices.min() < 1 or indices.max() > len(vertices):
        raise ValueError(f"Invalid vertex or face data: {path}")
    xyz = xyz.reshape(-1, 3)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Nonfinite vertex: {path}")
    return xyz, indices.reshape(-1, 3) - 1


def write_obj(path, vertices, faces):
    with Path(path).open("w", encoding="ascii") as stream:
        stream.write("# TeethPose: original mesh dimensions\n")
        np.savetxt(stream, vertices, fmt="v %.8f %.8f %.8f")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")


def read_stl(path):
    blob = path.read_bytes()
    triangle_count = int.from_bytes(blob[80:84], "little")
    if len(blob) == 84 + STL_TRIANGLE.itemsize * triangle_count:
        triangles = np.frombuffer(blob, dtype=STL_TRIANGLE, offset=84)
        vertices = triangles["vertices"].astype(np.float64).reshape(-1, 3)
    else:
        lines = (line.split() for line in blob.splitlines())
        coords = [line[1:] for line in lines if line and line[0].lower() == b"vertex"]
        vertices = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    if not len(vertices) or len(vertices) % 3 or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid STL triangles: {path}")
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    return vertices, faces


def write_stl(path, vertices, faces):
    triangles = np.zeros(len(faces), dtype=STL_TRIANGLE)
    points = vertices[faces]
    normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    norm = np.linalg.norm(normal, axis=1, keepdims=True)
    triangles["normal"] = np.divide(normal, norm, out=np.zeros_like(normal), where=norm > 0)
    triangles["vertices"] = points
    with path.open("wb") as stream:
        stream.write(b"TeethPose".ljust(80, b" "))
        stream.write(len(faces).to_bytes(4, "little"))
        triangles.tofile(stream)


def read_mesh(path):
    suffix = path.suffix.lower()
    if suffix == ".obj":
        return read_obj(path)
    if suffix == ".stl":
        return read_stl(path)
    raise ValueError(f"Expected a triangular OBJ or STL: {path}")


def write_mesh(path, vertices, faces):
    suffix = path.suffix.lower()
    if suffix == ".obj":
        write_obj(path, vertices, faces)
    elif suffix == ".stl":
        write_stl(path, vertices, faces)
    else:
        raise ValueError(f"Expected .obj or .stl output: {path}")


def sample_surface(vertices, faces, count, rng):
    triangles = vertices[faces]
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    areas = np.linalg.norm(np.cross(edge_a, edge_b), axis=1)
    total = areas.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Mesh has no positive-area surface")
    choices = rng.choice(len(faces), count, p=areas / total)
    u, v = rng.random((2, count, 1))
    u = np.sqrt(u)
    return triangles[choices, 0] + u * (1 - v) * edge_a[choices] + u * v * edge_b[choices]


def normalize(points):
    center = points.mean(axis=0)
    centered = points - center
    radius = np.linalg.norm(centered, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid point cloud radius")
    return (centered / radius).astype(np.float32), center, radius


def rotate(vertices, rotation, center):
    return (vertices - center) @ rotation.T + center
