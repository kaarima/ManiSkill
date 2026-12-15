# Koch v1.1

This is the 6DOF Koch v1.1 arm. The original assets are from [here](https://github.com/jess-moss/koch-v1-1) and were provided under a [Apache 2.0 License](LICENSE)

Changes made:
- Fixed joint limits and axes to reflect real world behavior
- Decomposed some collision meshes into separate convex meshes
- Remodelled some links to separate the motor from the 3D printer parts with semnatic annotations
- Renamed the joints to the LeRobot koch_follower motor names (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper)
- Moved each joint zero to the middle of its range of motion, which is what the LeRobot calibration uses, and made the joint limits symmetric around 0
