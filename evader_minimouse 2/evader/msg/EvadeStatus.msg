# What the evader brain is thinking, published every control cycle on /evade/status.
Header header
string state                    # INIT IDLE TRACKING DODGING DEFENDING HOLDING RETURNING ALIGNING FAULT DISABLED
bool enabled                    # false = dry run: plans are computed but the robot is not driven
bool shield                     # deflector deployed

# Most urgent ball (or the fastest one if none is a threat)
bool is_threat
uint32 track_id
float32 time_to_impact          # s (inf when not a threat)
float32 miss_distance           # m, predicted closest centre-to-centre distance
float32 ball_speed              # m/s

# Current plan
string plan                     # primitive name, e.g. back_0.35, arc_forward_left_1.5s, return_home
bool plan_feasible
float32 plan_clearance          # m beyond the safety margins (negative = inside them)
float32 plan_contact_clearance  # m between robot and ball bodies at the closest predicted moment

geometry_msgs/Pose2D home       # home pose in odom
float32 command_v               # m/s sent to /cmd_vel
float32 command_w               # rad/s
