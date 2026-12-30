import libsparse as _libsparse


def normalize_points(points):
    return (points.float() / 2 + 0.5).clamp(0, 1).contiguous()


def pcd_attn(keypoints, points, key_feat, point_kfeat, point_vfeat, weights, K, radius, coord_scale):
    """Four 24-channel heads. Search in [0, 1] and encode offsets in world coordinates."""
    return _libsparse.pcd_attn(
        normalize_points(keypoints),
        key_feat.float().contiguous(),
        normalize_points(points),
        point_kfeat.float().contiguous(),
        point_vfeat.float().contiguous(),
        weights.float().contiguous(),
        K,
        radius / 2,
        coord_scale,
        float(radius),
    )


def pcd_knn(keypoints, points, K: int, radius: float = 0.0):
    radius = radius / 2
    points = normalize_points(points)
    keypoints = normalize_points(keypoints)
    return _libsparse.pcd_knn(keypoints, points, K, radius)
