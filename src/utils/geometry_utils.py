def calculate_distance(point1, point2):
    return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2 + (point1[2] - point2[2]) ** 2) ** 0.5

def transform_point(point, transformation_matrix):
    import numpy as np
    point_homogeneous = np.append(point, 1)  # Convert to homogeneous coordinates
    transformed_point = transformation_matrix @ point_homogeneous
    return transformed_point[:3]  # Return to Cartesian coordinates

def calculate_angle_between_vectors(vector1, vector2):
    import numpy as np
    unit_vector1 = vector1 / np.linalg.norm(vector1)
    unit_vector2 = vector2 / np.linalg.norm(vector2)
    dot_product = np.dot(unit_vector1, unit_vector2)
    angle = np.arccos(np.clip(dot_product, -1.0, 1.0))  # Clamp value to avoid numerical errors
    return np.degrees(angle)  # Convert to degrees

def project_point_to_plane(point, plane_normal, plane_point):
    import numpy as np
    point_vector = np.array(point)
    plane_normal_vector = np.array(plane_normal)
    plane_point_vector = np.array(plane_point)

    d = np.dot(plane_normal_vector, plane_point_vector)
    t = (d - np.dot(plane_normal_vector, point_vector)) / np.dot(plane_normal_vector, plane_normal_vector)
    projection = point_vector + t * plane_normal_vector
    return projection.tolist()  # Convert back to list for consistency