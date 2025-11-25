import numpy as np
import open3d as o3d

def generate_point_cloud(depth_image, color_image=None):
    """
    Generate a 3D point cloud from a depth image and an optional color image.

    Parameters:
    - depth_image: A 2D numpy array representing the depth information.
    - color_image: A 3D numpy array representing the color information (optional).

    Returns:
    - pcd: An Open3D point cloud object.
    """
    height, width = depth_image.shape
    fx = 1.0  # Focal length in x
    fy = 1.0  # Focal length in y
    cx = width / 2  # Optical center x
    cy = height / 2  # Optical center y

    # Create a meshgrid for pixel coordinates
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    
    # Convert depth image to 3D coordinates
    z = depth_image
    x_3d = (x - cx) * z / fx
    y_3d = (y - cy) * z / fy

    # Stack to create a point cloud
    points = np.stack((x_3d, y_3d, z), axis=-1).reshape(-1, 3)

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if color_image is not None:
        # If color image is provided, add colors to the point cloud
        colors = color_image.reshape(-1, 3) / 255.0  # Normalize to [0, 1]
        pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd

def save_point_cloud(pcd, filename):
    """
    Save the point cloud to a file.

    Parameters:
    - pcd: An Open3D point cloud object.
    - filename: The filename to save the point cloud.
    """
    o3d.io.write_point_cloud(filename, pcd)