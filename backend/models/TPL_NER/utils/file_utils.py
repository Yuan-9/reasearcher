# -*- coding: utf-8 -*-
"""
文件工具函数
"""
import os
import json
import pickle
import csv
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Union, Tuple
import yaml
import logging

logger = logging.getLogger(__name__)


def ensure_dir(path: str) -> str:
    """
    确保目录存在，如果不存在则创建
    
    Args:
        path: 目录路径
        
    Returns:
        目录路径
    """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    return path


def read_json(file_path: str, encoding: str = 'utf-8') -> Dict[str, Any]:
    """
    读取JSON文件
    
    Args:
        file_path: 文件路径
        encoding: 文件编码
        
    Returns:
        JSON数据
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    try:
        with open(file_path, 'r', encoding=encoding) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON解析错误: {e}")


def write_json(data: Dict[str, Any], file_path: str, encoding: str = 'utf-8', indent: int = 2):
    """
    写入JSON文件
    
    Args:
        data: 要写入的数据
        file_path: 文件路径
        encoding: 文件编码
        indent: 缩进空格数
    """
    ensure_dir(os.path.dirname(file_path))
    
    with open(file_path, 'w', encoding=encoding) as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def read_yaml(file_path: str, encoding: str = 'utf-8') -> Dict[str, Any]:
    """
    读取YAML文件
    
    Args:
        file_path: 文件路径
        encoding: 文件编码
        
    Returns:
        YAML数据
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    try:
        with open(file_path, 'r', encoding=encoding) as f:
            return yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"YAML解析错误: {e}")


def write_yaml(data: Dict[str, Any], file_path: str, encoding: str = 'utf-8'):
    """
    写入YAML文件
    
    Args:
        data: 要写入的数据
        file_path: 文件路径
        encoding: 文件编码
    """
    ensure_dir(os.path.dirname(file_path))
    
    with open(file_path, 'w', encoding=encoding) as f:
        yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True)


def read_pickle(file_path: str) -> Any:
    """
    读取Pickle文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        Pickle数据
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    try:
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    except pickle.PickleError as e:
        raise ValueError(f"Pickle解析错误: {e}")


def write_pickle(data: Any, file_path: str):
    """
    写入Pickle文件
    
    Args:
        data: 要写入的数据
        file_path: 文件路径
    """
    ensure_dir(os.path.dirname(file_path))
    
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)


def read_csv(file_path: str, delimiter: str = ',', encoding: str = 'utf-8') -> List[Dict[str, Any]]:
    """
    读取CSV文件
    
    Args:
        file_path: 文件路径
        delimiter: 分隔符
        encoding: 文件编码
        
    Returns:
        CSV数据列表
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    try:
        with open(file_path, 'r', encoding=encoding) as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            return list(reader)
    except csv.Error as e:
        raise ValueError(f"CSV解析错误: {e}")


def write_csv(data: List[Dict[str, Any]], file_path: str, fieldnames: Optional[List[str]] = None, 
             delimiter: str = ',', encoding: str = 'utf-8'):
    """
    写入CSV文件
    
    Args:
        data: 要写入的数据
        file_path: 文件路径
        fieldnames: 字段名列表，如果为None则使用第一行的键
        delimiter: 分隔符
        encoding: 文件编码
    """
    if not data:
        raise ValueError("数据为空")
    
    ensure_dir(os.path.dirname(file_path))
    
    if fieldnames is None:
        fieldnames = list(data[0].keys())
    
    with open(file_path, 'w', encoding=encoding, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(data)


def read_text(file_path: str, encoding: str = 'utf-8') -> str:
    """
    读取文本文件
    
    Args:
        file_path: 文件路径
        encoding: 文件编码
        
    Returns:
        文本内容
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    with open(file_path, 'r', encoding=encoding) as f:
        return f.read()


def write_text(text: str, file_path: str, encoding: str = 'utf-8'):
    """
    写入文本文件
    
    Args:
        text: 要写入的文本
        file_path: 文件路径
        encoding: 文件编码
    """
    ensure_dir(os.path.dirname(file_path))
    
    with open(file_path, 'w', encoding=encoding) as f:
        f.write(text)


def read_lines(file_path: str, encoding: str = 'utf-8', strip: bool = True) -> List[str]:
    """
    按行读取文本文件
    
    Args:
        file_path: 文件路径
        encoding: 文件编码
        strip: 是否去除每行首尾空白
        
    Returns:
        行列表
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    with open(file_path, 'r', encoding=encoding) as f:
        lines = f.readlines()
    
    if strip:
        lines = [line.strip() for line in lines]
    
    return lines


def write_lines(lines: List[str], file_path: str, encoding: str = 'utf-8', add_newline: bool = True):
    """
    按行写入文本文件
    
    Args:
        lines: 行列表
        file_path: 文件路径
        encoding: 文件编码
        add_newline: 是否在每行末尾添加换行符
    """
    ensure_dir(os.path.dirname(file_path))
    
    with open(file_path, 'w', encoding=encoding) as f:
        for line in lines:
            if add_newline and not line.endswith('\n'):
                line += '\n'
            f.write(line)


def list_files(directory: str, pattern: str = "*", recursive: bool = False) -> List[str]:
    """
    列出目录中的文件
    
    Args:
        directory: 目录路径
        pattern: 文件模式
        recursive: 是否递归搜索
        
    Returns:
        文件路径列表
    """
    import glob
    
    if recursive:
        pattern = os.path.join(directory, "**", pattern)
        return glob.glob(pattern, recursive=True)
    else:
        pattern = os.path.join(directory, pattern)
        return glob.glob(pattern)


def get_file_size(file_path: str) -> int:
    """
    获取文件大小
    
    Args:
        file_path: 文件路径
        
    Returns:
        文件大小（字节）
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    return os.path.getsize(file_path)


def get_file_extension(file_path: str) -> str:
    """
    获取文件扩展名
    
    Args:
        file_path: 文件路径
        
    Returns:
        文件扩展名
    """
    return os.path.splitext(file_path)[1].lower()


def change_file_extension(file_path: str, new_extension: str) -> str:
    """
    更改文件扩展名
    
    Args:
        file_path: 文件路径
        new_extension: 新扩展名
        
    Returns:
        新文件路径
    """
    if not new_extension.startswith('.'):
        new_extension = '.' + new_extension
    
    return os.path.splitext(file_path)[0] + new_extension


def backup_file(file_path: str, backup_dir: Optional[str] = None, suffix: Optional[str] = None) -> str:
    """
    备份文件
    
    Args:
        file_path: 文件路径
        backup_dir: 备份目录，如果为None则使用原文件目录
        suffix: 备份文件后缀，如果为None则使用时间戳
        
    Returns:
        备份文件路径
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    import datetime
    
    if backup_dir is None:
        backup_dir = os.path.dirname(file_path)
    
    if suffix is None:
        suffix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    filename = os.path.basename(file_path)
    name, ext = os.path.splitext(filename)
    backup_filename = f"{name}_{suffix}{ext}"
    backup_path = os.path.join(backup_dir, backup_filename)
    
    ensure_dir(backup_dir)
    
    import shutil
    shutil.copy2(file_path, backup_path)
    
    return backup_path


def load_examples_from_file(file_path: str) -> List[Dict[str, Any]]:
    """
    从文件加载示例数据
    
    Args:
        file_path: 文件路径
        
    Returns:
        示例数据列表
    """
    ext = get_file_extension(file_path)
    
    if ext == '.json':
        return read_json(file_path)
    elif ext in ['.yaml', '.yml']:
        return read_yaml(file_path)
    elif ext == '.csv':
        return read_csv(file_path)
    elif ext == '.pkl':
        return read_pickle(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")


def save_examples_to_file(examples: List[Dict[str, Any]], file_path: str):
    """
    保存示例数据到文件
    
    Args:
        examples: 示例数据列表
        file_path: 文件路径
    """
    ext = get_file_extension(file_path)
    
    if ext == '.json':
        write_json(examples, file_path)
    elif ext in ['.yaml', '.yml']:
        write_yaml(examples, file_path)
    elif ext == '.csv':
        write_csv(examples, file_path)
    elif ext == '.pkl':
        write_pickle(examples, file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")