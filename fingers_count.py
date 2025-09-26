import cv2
import mediapipe as mp
import math

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,  # Real-time mode
    max_num_hands=2,          # Detect up to two hands
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Finger tip and middle joint indices (for each finger except thumb)
finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky tips
finger_pips = [6, 10, 14, 18]  # Corresponding middle joints (PIP)
thumb_tip = 4                  # Thumb tip
thumb_mcp = 2                  # Thumb base joint (MCP)
wrist = 0                      # Wrist landmark

# Open webcam
cap = cv2.VideoCapture(0)  # 0 is the default camera

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

def calculate_distance(landmark1, landmark2):
    """Calculate Euclidean distance between two landmarks in normalized coordinates."""
    return math.sqrt(
        (landmark1.x - landmark2.x) ** 2 +
        (landmark1.y - landmark2.y) ** 2 +
        (landmark1.z - landmark2.z) ** 2
    )

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for a mirror effect
    frame = cv2.flip(frame, 1)

    # Convert to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame
    results = hands.process(rgb_frame)

    left_finger_count = 0
    left_wrist_state = "Unknown"
    right_finger_count = 0
    right_wrist_state = "Unknown"

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            # Determine if left or right hand
            label = hand_handedness.classification[0].label  # 'Left' or 'Right'
            is_left = label == 'Left'

            # Draw hand landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get landmarks list
            landmarks = hand_landmarks.landmark

            # Count thumb (adjusted for left/right hand)
            thumb_raised = landmarks[thumb_tip].x > landmarks[thumb_mcp].x if is_left else landmarks[thumb_tip].x < landmarks[thumb_mcp].x
            finger_count = 1 if thumb_raised else 0

            # Count other fingers (same for both hands, assuming palm facing camera)
            for tip, pip in zip(finger_tips, finger_pips):
                if landmarks[tip].y < landmarks[pip].y:  # Tip above PIP means finger is raised
                    finger_count += 1

            # Wrist state detection
            total_distance = 0
            for tip in [thumb_tip] + finger_tips:
                total_distance += calculate_distance(landmarks[wrist], landmarks[tip])
            avg_distance = total_distance / 5  # Average over 5 fingers

            # Normalize by hand size (distance from wrist to index MCP)
            hand_size = calculate_distance(landmarks[wrist], landmarks[5])  # Index finger MCP
            normalized_distance = avg_distance / hand_size if hand_size > 0 else 0

            # Threshold for open/closed (tweak if needed)
            threshold = 0.7
            wrist_state = "Open" if normalized_distance > threshold else "Closed"

            # Assign to left or right
            if is_left:
                left_finger_count = finger_count
                left_wrist_state = wrist_state
            else:
                right_finger_count = finger_count
                right_wrist_state = wrist_state

    # Display info for left and right hands
    cv2.putText(frame, f'Left Hand - Fingers: {left_finger_count}, Wrist: {left_wrist_state}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f'Right Hand - Fingers: {right_finger_count}, Wrist: {right_wrist_state}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Show the frame
    cv2.imshow('Two Hands Finger Count & Wrist State AI', frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
hands.close()