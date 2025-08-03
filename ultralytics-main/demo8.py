from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/论文实验所需/ABC.yaml', verbose=True)  # verbose=True查看网络结构
    model.train(
        data="crack.yaml",  # 数据集 YAML 路径
        epochs=500,  # 训练轮次
        # name="crack_training",   #自定义训练结果保存的命名
        imgsz=640,  # 训练图像尺寸
        device="0",  # 运行设备，例如 device=0 或 device=0,1,2,3 或 device=cpu
        val=True,
        save_dir="D:\\E\\YOLOV8\\ultralytics-main\\runs\\论文实验所需\\",   #运行结果的保存
        # pretrained = False,  #是否采用预训练
        # workers=8   #表示 数据加载时使用 8 个 CPU 线程 进行并行处理，这个参数主要影响 数据预处理和加载的速度，而不影响模型的训练逻辑
        # amp=False,  # 是否启动混合精度推理,在构建小波变换时要取消
        batch=8,
        patience=0,
    )
