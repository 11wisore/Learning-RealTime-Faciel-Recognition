import cv2
from fer.fer import FER

# Initializing the webcam
camera = cv2.VideoCapture(0)

# Initializing the FER model for emtion detection
detector = FER()

while True :
    # read return two values, one for is we do find a frame (boolean), and frame (the actual image)
    ret, frame = camera.read()

    if not ret: 
        print("Can't receive frame (stream end?). Exiting...")
        break

    # Detect emotions in the frame
    faces = detector.detect_emotions(frame)

        # Drawing rectangles around the faces that we've found and diplaying the emotions
    for face in faces :
        x,y,w,h = face["box"]

        # getting the emotion with the max score
        emotion, score = max(face["emotions"].items(), key= lambda item:item[1])

        # drawing rectangle around the face
        cv2.rectangle(frame,(x,y), (x+w, y+h), (0,255,0),4)

        # Displaying the label at the top of the bounding box
        cv2.putText(frame, f"{emotion}: {score:.2f}", (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0),2)

        # Display the output frame
    cv2.imshow("Facial Emotion Recognition", frame)

    # Breaking the loop
    if cv2.waitKey(1) == ord('q'):
        break 
    
# release webcam and destroy windows
camera.release()
cv2.destroyAllWindows()
1