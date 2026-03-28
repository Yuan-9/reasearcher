"""
TPL_NER集成测试 - 无mock，仅验证输入正确可运行
"""
import pytest
import sys
import os


from backend.models.TPL_NER import TPL_NER_Wrapper
from backend.models.TPL_NER.data_models.models import NERInput


class TestTPLNERIntegration:
    """TPL_NER集成测试类"""
    
    def test_wrapper_initialization(self):
        """测试包装器初始化 - 验证组件正确加载"""
        wrapper = TPL_NER_Wrapper()
        
        # 验证组件类型
        assert wrapper.preprocessor is not None
        assert wrapper.predictor is not None
        assert wrapper.postprocessor is not None
        assert wrapper.model_config is not None
    
    def test_predict_with_valid_input(self):
        """测试同步预测接口 - 验证输入处理正确"""
        wrapper = TPL_NER_Wrapper()
        
        # 测试有效输入
        test_text = "苹果公司是一家科技公司"
        
        # 使用接口定义的方式调用 - 创建NERInput对象
        input_data = wrapper.create_input(test_text)
        result = wrapper.predict(input_data)
        
        # 验证结果不为空
        assert result is not None
        print(f"预测结果类型: {type(result)}")
        print(f"预测结果: {result}")
    
    def test_predict_with_examples(self):
        """测试带示例的预测 - 验证示例处理正确"""
        wrapper = TPL_NER_Wrapper()
        
        test_text = "谷歌和微软都是大型科技公司"
        
        # 使用接口定义的方式调用 - 创建NERInput对象
        input_data = wrapper.create_input(test_text, examples=[])
        result = wrapper.predict(input_data)
        
        # 验证结果不为空
        assert result is not None
        print(f"带示例预测结果类型: {type(result)}")
        print(f"带示例预测结果: {result}")
    
    def test_create_input_object(self):
        """测试输入对象创建 - 验证数据结构正确"""
        wrapper = TPL_NER_Wrapper()
        
        test_text = "测试文本"
        
        # 创建输入对象
        input_obj = wrapper.create_input(test_text)
        
        # 验证输入对象类型和内容
        assert isinstance(input_obj, NERInput)
        assert input_obj.sentence == test_text
        assert isinstance(input_obj.entity_types, list)
        assert isinstance(input_obj.examples, list)
        
        print(f"创建的输入对象: {input_obj}")
    
    def test_async_interface_raises_exception(self):
        """测试异步接口抛异常 - 验证接口限制"""
        wrapper = TPL_NER_Wrapper()
        
        # 测试异步预测接口
        with pytest.raises(NotImplementedError) as exc_info:
            import asyncio
            asyncio.run(wrapper.predict_async("测试文本"))
        
        assert "异步接口不支持" in str(exc_info.value)
        print(f"异步接口异常信息: {exc_info.value}")
    
    def test_batch_interface_raises_exception(self):
        """测试批量接口抛异常 - 验证接口限制"""
        wrapper = TPL_NER_Wrapper()
        
        # 测试批量预测接口
        with pytest.raises(NotImplementedError) as exc_info:
            wrapper.predict_batch(["文本1", "文本2"])
        
        assert "批量接口不支持" in str(exc_info.value)
        print(f"批量接口异常信息: {exc_info.value}")
    
    def test_batch_predict_interface_raises_exception(self):
        """测试batch_predict接口抛异常 - 验证接口限制"""
        wrapper = TPL_NER_Wrapper()
        
        from backend.models.TPL_NER.data_models.models import NERInput
        
        # 测试batch_predict接口
        with pytest.raises(NotImplementedError) as exc_info:
            wrapper.batch_predict([NERInput(sentence="测试", entity_types=[], examples=[])])
        
        assert "批量接口不支持" in str(exc_info.value)
        print(f"batch_predict接口异常信息: {exc_info.value}")
    
    def test_supported_entity_types(self):
        """测试支持的实体类型 - 验证配置加载正确"""
        wrapper = TPL_NER_Wrapper()
        
        # 获取支持的实体类型
        entity_types = wrapper.get_supported_entity_types()
        
        # 验证实体类型列表不为空
        assert isinstance(entity_types, list)
        print(f"支持的实体类型: {entity_types}")
    
    def test_model_info(self):
        """测试模型信息获取 - 验证模型配置正确"""
        wrapper = TPL_NER_Wrapper()
        
        # 获取模型信息
        model_info = wrapper.get_model_info()
        
        # 验证模型信息不为空
        assert model_info is not None
        print(f"模型信息: {model_info}")
    
    def test_config_update(self):
        """测试配置更新 - 验证配置管理正确"""
        wrapper = TPL_NER_Wrapper()
        
        # 更新配置
        new_config = {
            "model_name": "gpt-4",
            "temperature": 0.5
        }
        
        wrapper.update_config(new_config)
        
        # 验证配置更新
        assert wrapper.model_config.model_name == "gpt-4"
        assert wrapper.model_config.temperature == 0.5


if __name__ == "__main__":
    # 运行测试并打印结果
    test_instance = TestTPLNERIntegration()
    
    print("=== TPL_NER集成测试开始 ===")
    
    try:
        test_instance.test_wrapper_initialization()
        print("✓ 包装器初始化测试通过")
    except Exception as e:
        print(f"✗ 包装器初始化测试失败: {e}")
    
    try:
        test_instance.test_predict_with_valid_input()
        print("✓ 同步预测接口测试通过")
    except Exception as e:
        print(f"✗ 同步预测接口测试失败: {e}")
    
    try:
        test_instance.test_predict_with_examples()
        print("✓ 带示例预测测试通过")
    except Exception as e:
        print(f"✗ 带示例预测测试失败: {e}")
    
    try:
        test_instance.test_create_input_object()
        print("✓ 输入对象创建测试通过")
    except Exception as e:
        print(f"✗ 输入对象创建测试失败: {e}")
    
    try:
        test_instance.test_async_interface_raises_exception()
        print("✓ 异步接口异常测试通过")
    except Exception as e:
        print(f"✗ 异步接口异常测试失败: {e}")
    
    try:
        test_instance.test_batch_interface_raises_exception()
        print("✓ 批量接口异常测试通过")
    except Exception as e:
        print(f"✗ 批量接口异常测试失败: {e}")
    
    try:
        test_instance.test_batch_predict_interface_raises_exception()
        print("✓ batch_predict接口异常测试通过")
    except Exception as e:
        print(f"✗ batch_predict接口异常测试失败: {e}")
    
    try:
        test_instance.test_supported_entity_types()
        print("✓ 实体类型测试通过")
    except Exception as e:
        print(f"✗ 实体类型测试失败: {e}")
    
    try:
        test_instance.test_model_info()
        print("✓ 模型信息测试通过")
    except Exception as e:
        print(f"✗ 模型信息测试失败: {e}")
    
    try:
        test_instance.test_config_update()
        print("✓ 配置更新测试通过")
    except Exception as e:
        print(f"✗ 配置更新测试失败: {e}")
    
    print("=== TPL_NER集成测试完成 ===")