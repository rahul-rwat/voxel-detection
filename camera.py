import cv2

def find_available_cameras():
    """
    Checks for available camera indices on the system.
    """
    print("Searching for available cameras...")
    available_cameras = []
    # Check indices from 0 to 9
    for i in range(10):
        # Attempt to capture a frame from the camera at index i
        cap = cv2.VideoCapture(i)
        if cap is not None and cap.isOpened():
            print(f"  [SUCCESS] Camera found at index: {i}")
            available_cameras.append(i)
            # Release the camera to make it available for other applications
            cap.release()
        else:
            print(f"  [FAILURE] No camera found at index: {i}")
    
    if not available_cameras:
        print("\nNo cameras were found. Please ensure they are connected and permissions are correct.")
    else:
        print(f"\nFound {len(available_cameras)} camera(s).")
        print(f"Use this list for your configuration: camera_indices = {available_cameras}")

if __name__ == "__main__":
    find_available_cameras()
