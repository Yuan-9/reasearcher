import shutil
import zipfile

# 原始文件名
original_file_name = '../data/2.json'

# 需要改变的文件名
new_file_names = ['pred-5-1.json', 'pred-10-1.json', 'pred-5-5.json', 'pred-10-5.json']

# 对于每一个新的文件名
for new_file_name in new_file_names:
    # 复制并重命名文件
    shutil.copy(original_file_name, new_file_name)

# 创建一个新的zip文件
with zipfile.ZipFile('5.zip', 'w') as zipf:
    # 将每一个新的文件添加到zip文件
    for new_file_name in new_file_names:
        zipf.write(new_file_name)
