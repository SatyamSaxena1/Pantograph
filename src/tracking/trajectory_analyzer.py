"""
Trajectory Analyzer for Pantograph Contact Points
Analyzes movement patterns, velocities, and wire interaction
"""

from collections import deque
import numpy as np
from typing import Dict, List, Optional, Tuple, Any


class TrajectoryAnalyzer:
    """
    Analyzes pantograph contact point trajectories for:
    - Movement statistics (velocity, acceleration)
    - Wire interaction patterns
    - Anomaly detection for predictive maintenance
    """
    
    def __init__(self, max_length: int = 100, smoothing_window: int = 5):
        """
        Initialize trajectory analyzer.
        
        Args:
            max_length: Maximum trajectory history length
            smoothing_window: Window size for moving average smoothing
        """
        self.trajectories: Dict[str, deque] = {}
        self.max_length = max_length
        self.smoothing_window = smoothing_window

    def add_contact_point(self, pantograph_id: str, point: Tuple[float, float, float]):
        """Add a contact point to a pantograph's trajectory."""
        if pantograph_id not in self.trajectories:
            self.trajectories[pantograph_id] = deque(maxlen=self.max_length)
        self.trajectories[pantograph_id].append(point)

    def get_trajectory(self, pantograph_id: str) -> List[Tuple[float, float, float]]:
        """Get trajectory for a specific pantograph."""
        return list(self.trajectories.get(pantograph_id, []))

    def analyze_trajectory(self, pantograph_id: str) -> Optional[Dict[str, Any]]:
        """Analyze trajectory for a specific pantograph."""
        trajectory = self.get_trajectory(pantograph_id)
        if len(trajectory) < 2:
            return None

        trajectory_array = np.array(trajectory)
        displacement = trajectory_array[-1] - trajectory_array[0]
        distance = np.linalg.norm(displacement)
        
        return {
            'length': len(trajectory),
            'distance': distance,
            'start_point': trajectory[0],
            'end_point': trajectory[-1]
        }

    def compute_statistics(self, contact_points: np.ndarray) -> Dict[str, Any]:
        """
        Compute comprehensive statistics for contact points.
        
        Args:
            contact_points: Array of 3D contact points (N, 3)
            
        Returns:
            Dictionary with trajectory statistics
        """
        if len(contact_points) < 2:
            return {
                'num_points': len(contact_points),
                'message': 'Insufficient points for analysis'
            }
        
        points = np.array(contact_points)
        
        # Basic statistics
        stats = {
            'num_points': len(points),
            'mean_position': points.mean(axis=0).tolist(),
            'std_position': points.std(axis=0).tolist(),
            'min_position': points.min(axis=0).tolist(),
            'max_position': points.max(axis=0).tolist(),
        }
        
        # Displacement analysis
        displacements = np.diff(points, axis=0)
        distances = np.linalg.norm(displacements, axis=1)
        
        stats['total_distance'] = float(distances.sum())
        stats['mean_step_distance'] = float(distances.mean())
        stats['max_step_distance'] = float(distances.max())
        
        # Velocity (assuming unit time between frames)
        velocities = displacements  # dx/dt where dt=1
        speeds = np.linalg.norm(velocities, axis=1)
        
        stats['mean_speed'] = float(speeds.mean())
        stats['max_speed'] = float(speeds.max())
        stats['min_speed'] = float(speeds.min())
        
        # Acceleration
        if len(points) >= 3:
            accelerations = np.diff(velocities, axis=0)
            acc_magnitudes = np.linalg.norm(accelerations, axis=1)
            stats['mean_acceleration'] = float(acc_magnitudes.mean())
            stats['max_acceleration'] = float(acc_magnitudes.max())
        
        # Vertical movement analysis (important for pantograph-wire contact)
        z_values = points[:, 2] if points.shape[1] > 2 else points[:, 1]
        stats['z_mean'] = float(z_values.mean())
        stats['z_std'] = float(z_values.std())
        stats['z_range'] = float(z_values.max() - z_values.min())
        
        # Detect oscillation (periodic up/down movement)
        z_diff = np.diff(z_values)
        sign_changes = np.sum(np.diff(np.sign(z_diff)) != 0)
        stats['z_oscillations'] = int(sign_changes // 2)
        
        # Smoothness score (lower = smoother)
        if len(points) >= 3:
            angles = self._compute_trajectory_angles(points)
            stats['smoothness_score'] = float(np.std(angles)) if len(angles) > 0 else 0.0
        
        return stats
    
    def _compute_trajectory_angles(self, points: np.ndarray) -> np.ndarray:
        """Compute angles between consecutive trajectory segments."""
        if len(points) < 3:
            return np.array([])
        
        vectors = np.diff(points, axis=0)
        angles = []
        
        for i in range(len(vectors) - 1):
            v1 = vectors[i]
            v2 = vectors[i + 1]
            
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            
            if norm1 > 1e-6 and norm2 > 1e-6:
                cos_angle = np.dot(v1, v2) / (norm1 * norm2)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.arccos(cos_angle)
                angles.append(angle)
        
        return np.array(angles)
    
    def smooth_trajectory(self, points: np.ndarray) -> np.ndarray:
        """Apply moving average smoothing to trajectory."""
        if len(points) < self.smoothing_window:
            return points
        
        smoothed = np.zeros_like(points)
        half_window = self.smoothing_window // 2
        
        for i in range(len(points)):
            start = max(0, i - half_window)
            end = min(len(points), i + half_window + 1)
            smoothed[i] = points[start:end].mean(axis=0)
        
        return smoothed
    
    def detect_anomalies(
        self, 
        points: np.ndarray, 
        velocity_threshold: float = 3.0,
        acceleration_threshold: float = 5.0
    ) -> List[Dict[str, Any]]:
        """
        Detect anomalous movements (potential issues).
        
        Args:
            points: Trajectory points
            velocity_threshold: Std deviations for velocity anomaly
            acceleration_threshold: Std deviations for acceleration anomaly
            
        Returns:
            List of anomaly dictionaries
        """
        anomalies = []
        
        if len(points) < 3:
            return anomalies
        
        # Compute velocities and accelerations
        velocities = np.diff(points, axis=0)
        speeds = np.linalg.norm(velocities, axis=1)
        
        accelerations = np.diff(velocities, axis=0)
        acc_mags = np.linalg.norm(accelerations, axis=1)
        
        # Detect velocity anomalies
        speed_mean = speeds.mean()
        speed_std = speeds.std()
        
        for i, speed in enumerate(speeds):
            if speed_std > 0 and abs(speed - speed_mean) > velocity_threshold * speed_std:
                anomalies.append({
                    'type': 'velocity_spike',
                    'frame_idx': i + 1,
                    'value': float(speed),
                    'threshold': float(speed_mean + velocity_threshold * speed_std)
                })
        
        # Detect acceleration anomalies
        acc_mean = acc_mags.mean()
        acc_std = acc_mags.std()
        
        for i, acc in enumerate(acc_mags):
            if acc_std > 0 and abs(acc - acc_mean) > acceleration_threshold * acc_std:
                anomalies.append({
                    'type': 'acceleration_spike',
                    'frame_idx': i + 2,
                    'value': float(acc),
                    'threshold': float(acc_mean + acceleration_threshold * acc_std)
                })
        
        return anomalies


# Backward compatible function
def analyze_trajectory(contact_points: np.ndarray) -> Dict[str, Any]:
    """
    Analyze trajectory (backward compatible function).
    
    Args:
        contact_points: Array of contact points
        
    Returns:
        Statistics dictionary
    """
    analyzer = TrajectoryAnalyzer()
    return analyzer.compute_statistics(contact_points)