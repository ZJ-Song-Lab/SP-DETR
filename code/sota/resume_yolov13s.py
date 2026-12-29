from ultralytics import YOLO


def main():
    model = YOLO(r"runs\sota\yolov13s_s13\weights\last.pt")
    model.train(resume=True)
    print("RESUME_DONE")


if __name__ == "__main__":
    main()
