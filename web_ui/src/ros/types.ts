export type HandSide = "left" | "right";

export interface RosTime {
  sec: number;
  nanosec: number;
}

export interface RosHeader {
  stamp: RosTime;
  frame_id: string;
}

export interface Point3 {
  x: number;
  y: number;
  z: number;
}

export type RotationMatrix3 = readonly [
  number, number, number,
  number, number, number,
  number, number, number,
];

export interface Float64MultiArrayMessage {
  data: number[];
  layout?: {
    dim: unknown[];
    data_offset: number;
  };
}

export interface Vector3StampedMessage {
  header: RosHeader;
  vector: Point3;
}

export interface JointStateMessage {
  header: RosHeader;
  name: string[];
  position: number[];
  velocity: number[];
  effort: number[];
}

export interface GraspDebugMessage {
  header: RosHeader;
  finger_ids: number[] | string;
  active_finger_ids?: number[] | string;
  fingertip_positions: Point3[];
  surface_feedback_valid?: boolean;
  surface_feedback_final_valid?: boolean;
  surface_feedback_snapshot_id?: number;
  surface_feedback_contact_points?: Point3[];
  surface_feedback_slope?: number;
  surface_feedback_offset_m?: number;
  surface_feedback_applied_m?: number[];
  surface_feedback_applied_valid?: boolean[];
  surface_feedback_ik_status?: string;
  geometric_centroid: Point3;
  virtual_centroid: Point3;
  relative_rotation_start_centroid?: Point3;
  relative_rotation_pivot?: Point3;
  relative_rotation_axis?: Point3;
  relative_rotation_target_rad?: number;
  relative_rotation_current_rad?: number;
  relative_rotation_error_rad?: number;
  relative_rotation_angular_velocity?: number;
  relative_rotation_command_moment?: number;
  rotation_pointcloud_valid?: boolean;
  rotation_pair_angle_valid?: boolean;
  rotation_pair_angle_rad?: number;
  rotation_fit_rms_m?: number;
  rotation_fit_drive_scale?: number;
  grasp_position_reference_valid?: boolean;
  grasp_position_hold_active?: boolean;
  grasp_position_reference?: Point3;
  grasp_position_error?: Point3;
  grasp_position_force?: Point3;
  grasp_position_rotation_scale?: number;
  grasp_position_status?: string;
  relative_rotation_phase?: string;
  relative_rotation_control_mode?: string;
  relative_translation_start_centroid?: Point3;
  relative_translation_target_centroid?: Point3;
  relative_translation_delta?: Point3;
  relative_translation_error?: Point3;
  relative_translation_centroid_velocity?: Point3;
  relative_translation_command_force?: Point3;
  relative_translation_force_scale?: number;
  relative_translation_phase?: string;
  relative_translation_control_mode?: string;
  relative_translation_position_torques?: number[];
  inactive_collision_avoidance_offsets_rad?: number[];
  inactive_collision_avoidance_active?: boolean[];
  alpha: number[];
  grasp_forces: Point3[];
  translation_forces: Point3[];
  rotation_forces: Point3[];
  collision_forces: Point3[];
  total_forces: Point3[];
  translation_torques?: number[];
  controller_torques: number[];
  commanded_efforts: number[];
  grasp_type: number;
  pose_type: number;
  teaching_mode: boolean;
  controller_state: string;
  controller_phase: string;
}

export type RosConnectionStatus =
  | "connecting"
  | "connected"
  | "disconnected"
  | "error";

export function decodeFingerIds(value: number[] | string): number[] {
  if (Array.isArray(value)) {
    return value.map(Number);
  }

  try {
    const binary = window.atob(value);
    return Array.from(binary, (character) => character.charCodeAt(0));
  } catch {
    return [];
  }
}

export function vectorMagnitude(vector: Point3 | undefined): number {
  if (!vector) return 0;
  return Math.hypot(vector.x, vector.y, vector.z);
}
