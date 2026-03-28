# -*- coding: utf-8 -*-
"""
核心模块
"""
from .predictor import TPL_NER_Predictor
from .preprocessor import TPL_NER_Preprocessor
from .postprocessor import TPL_NER_Postprocessor

__all__ = ['TPL_NER_Predictor', 'TPL_NER_Preprocessor', 'TPL_NER_Postprocessor']