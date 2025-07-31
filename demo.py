from AIDetector_pytorch import Detector
import imutils
import cv2
import datetime
import time

def main():

    name = 'demo'

    det = Detector()
    # cap = cv2.VideoCapture('E:/视频/行人监控/test01.mp4')
    # fps = int(cap.get(5))
    # print('fps:', fps)
    
    # Try different video sources in order of preference
    video_sources = [
        '004.mp4',
        # '003.avi',
        # 'test01.mp4',  # Try local test video
        0,  # Use webcam as fallback
    ]
    
    cap = None
    for source in video_sources:
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            print(f'Successfully opened video source: {source}')
            break
        else:
            cap.release()
    
    if not cap or not cap.isOpened():
        print("Could not open any video source. Using webcam as fallback.")
        cap = cv2.VideoCapture(0)
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30  # Default to 30 fps if we can't get the actual fps
        print(f'Could not get FPS from video, using default: {fps}')
    else:
        print(f'fps: {fps}')
    
    t = int(1000/fps)
    frame_count = 0
    videoWriter = None
    
    iso_string = datetime.datetime.now().isoformat(timespec='seconds').replace(':', '-')
    result_filename = f'result_{iso_string}.mp4'
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames in input video: {total_frames}")

    while True:

        try:
            _, im = cap.read()
            if im is None:
                break
            
            time_start = time.time()
            result = det.feedCap(im)
            result = result['frame']
            result = imutils.resize(result, height=500)
            if videoWriter is None:
                fourcc = cv2.VideoWriter_fourcc(
                    'm', 'p', '4', 'v')  # opencv3.0
                videoWriter = cv2.VideoWriter(
                    result_filename, fourcc, fps, (result.shape[1], result.shape[0]))

            videoWriter.write(result)
            frame_count += 1
            cv2.imshow(name, result)
            cv2.waitKey(1)
            time_end = time.time()
            print(f'frame {frame_count}/{total_frames} done, time: {time_end - time_start}')

            # if cv2.getWindowProperty(name, cv2.WND_PROP_AUTOSIZE) < 1:
            #     print('退出')
            #     break
        except Exception as e:
            print(e)
            break

    cap.release()
    videoWriter.release()
    cv2.destroyAllWindows()
    
    print(f"Total frames written: {frame_count}")

if __name__ == '__main__':
    
    main()