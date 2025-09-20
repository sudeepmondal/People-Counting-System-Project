import cv2

ip = "192.168.1.77"
user = "admin"
password = "123456"

paths = [
    "live",
    "h264",
    "h264/ch1/main/av_stream",
    "Streaming/Channels/101",
    "cam/realmonitor?channel=1&subtype=0",
    "user=admin_password=123456_channel=1_stream=0.sdp?real_stream",
    "live0.264",
    "videoMain",
    "ch0_0.h264",
    "0",  # Some generic cams
    "stream1",
    "stream=0.sdp",
]

working_urls = []

print("🔍 Testing possible RTSP paths...\n")

for path in paths:
    rtsp_url = f"rtsp://{user}:{password}@{ip}:554/{path}"
    print(f"Testing: {rtsp_url}")

    cap = cv2.VideoCapture(rtsp_url)
    ret, frame = cap.read()
    if ret:
        print(f"✅ Success: {rtsp_url}")
        working_urls.append(rtsp_url)
        cap.release()
        break
    else:
        print(f"❌ Failed: {rtsp_url}")
    cap.release()

print("\n🎯 Working RTSP URL(s):")
for url in working_urls:
    print(url)

if not working_urls:
    print("❌ No working RTSP URL found. Try ONVIF Device Manager or check camera settings.")
