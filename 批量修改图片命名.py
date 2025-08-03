import os

def batch_rename_images(directory, prefix="TB", start_index=1):
    """
    批量重命名目录中的图片文件。

    :param directory: 图片所在的目录路径
    :param prefix: 新文件名的前缀，默认为 "img_"
    :param start_index: 起始索引，默认为 1
    """
    # 支持的图片文件扩展名
    image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff']

    # 获取目录中的所有文件
    files = os.listdir(directory)

    # 过滤出图片文件
    image_files = [f for f in files if os.path.splitext(f)[1].lower() in image_extensions]

    # 按文件名排序
    image_files.sort()

    # 重命名图片文件
    for index, filename in enumerate(image_files, start=start_index):
        # 获取文件扩展名
        ext = os.path.splitext(filename)[1]

        # 构建新文件名
        new_filename = f"{prefix}{index}{ext}"

        # 获取文件的完整路径
        old_file_path = os.path.join(directory, filename)
        new_file_path = os.path.join(directory, new_filename)

        # 重命名文件
        os.rename(old_file_path, new_file_path)
        print(f"Renamed: {filename} -> {new_filename}")

# 使用示例
if __name__ == "__main__":
    # 指定图片所在的目录
    image_directory = "D:\\zhuomian\\纵向"

    # 批量重命名图片
    batch_rename_images(image_directory, prefix="TC", start_index=1)