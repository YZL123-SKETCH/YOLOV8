import os
import cv2

if __name__ == '__main__':
    # 改为自己图片的路径，以及想要保存的路径
    dataDir = r"D:\zhuomian\mydata\val\images"
    saveDir = r"D:\zhuomian\mydata\val\images1"

    # 创建目标文件夹
    if not os.path.exists(saveDir):
        os.makedirs(saveDir)

    # 遍历源文件夹内的所有文件
    for pic in os.listdir(dataDir):
        # 找出每个文件的完整路径
        old_path = os.path.join(dataDir, pic)

        # OpenCV的imread读取图片
        new_img = cv2.imread(old_path)

        # 检查图片是否成功读取
        if new_img is None:
            print(f"无法读取图片: {old_path}")
            continue  # 跳过无法读取的文件

        # 图片在新文件夹中的完整路径
        new_path = os.path.join(saveDir, pic)

        # 将图片保存到新路径
        cv2.imwrite(new_path, new_img)
        print(f"已保存: {new_path}")

    print("图片转换完成！")