"""
LLM_Proto Integration Test - No mocking, only verify input correctness and end-to-end execution
"""
import pytest
import asyncio
import os
import sys



from models.LLM_Proto import LLM_ProtoInference


class TestLLMProtoIntegration:
    """LLM_Proto Integration Test Class"""
    
    def test_basic_prediction_with_real_api(self):
        """Test basic prediction with real API - verify input processing and execution"""
        # Initialize model with real API configuration
        model = LLM_ProtoInference()
        
        # Configure real API (using provided API key)
        volcengine_config = {
            "api_key": "3dc39958-fb09-4d9b-82ea-ad7fc6fc02be",
            "model": "deepseek-v3-1-terminus",
            "base_url": "https://ark.cn-beijing.volces.com/api/v3"
        }
        
        # Import WaydownInference to replace the mock
        from models.Waydown.waydown_inference import WaydownInference
        model.waydown_inference = WaydownInference(
            chatbot_type="volcengine",
            chatbot_config=volcengine_config,
            m=2
        )
        
        # Create test entities
        entity1 = {"name": "Apple", "start": 0, "end": 5}
        entity2 = {"name": "iPhone", "start": 25, "end": 31}
        
        # Create examples for candidate relations
        examples = {
            "producer": [
                {
                    "sentence": "Samsung produces Galaxy phones",
                    "entity1": {"name": "Samsung"},
                    "entity2": {"name": "Galaxy"}
                }
            ],
            "founder": [
                {
                    "sentence": "Steve Jobs founded Apple",
                    "entity1": {"name": "Steve Jobs"},
                    "entity2": {"name": "Apple"}
                }
            ]
        }
        
        # Test sentence
        sentence = "Apple announced the new iPhone yesterday"
        candidate_relations = ["producer", "founder"]
        
        # Execute prediction
        result = model.predict(
            sentence=sentence,
            entity1=entity1,
            entity2=entity2,
            candidate_relations=candidate_relations,
            examples=examples
        )
        
        # Verify result structure
        assert result is not None
        assert isinstance(result, dict)
        assert 'relation' in result
        assert 'confidence' in result
        
        # Print results for verification
        print(f"Input sentence: {sentence}")
        print(f"Entity 1: {entity1['name']}, Entity 2: {entity2['name']}")
        print(f"Predicted relation: {result['relation']}")
        print(f"Confidence: {result['confidence']}")
    
    def test_simple_prediction_with_mock_fallback(self):
        """Test simple prediction with mock fallback - verify basic functionality"""
        # Initialize model with default mock configuration
        model = LLM_ProtoInference()
        
        # Create simple test case
        entity1 = {"name": "Microsoft", "start": 0, "end": 9}
        entity2 = {"name": "GitHub", "start": 19, "end": 25}
        
        examples = {
            "acquired": [
                {
                    "sentence": "Google acquired YouTube",
                    "entity1": {"name": "Google"},
                    "entity2": {"name": "YouTube"}
                }
            ]
        }
        
        sentence = "Microsoft acquired GitHub for 7.5 billion dollars"
        candidate_relations = ["acquired"]
        
        # Execute prediction
        result = model.predict(
            sentence=sentence,
            entity1=entity1,
            entity2=entity2,
            candidate_relations=candidate_relations,
            examples=examples
        )
        
        # Verify result is not None and has correct structure
        assert result is not None
        assert isinstance(result, dict)
        assert 'relation' in result
        assert 'confidence' in result
        
        print(f"Mock test - Input: {sentence}")
        print(f"Mock test - Entities: {entity1['name']} -> {entity2['name']}")
        print(f"Mock test - Result: {result}")
    
    def test_batch_prediction_basic(self):
        """Test batch prediction - verify batch processing works"""
        model = LLM_ProtoInference()
        
        # Prepare batch data
        examples = {
            "founded": [
                {
                    "sentence": "Bill Gates founded Microsoft",
                    "entity1": {"name": "Bill Gates"},
                    "entity2": {"name": "Microsoft"}
                }
            ]
        }
        
        batch_data = [
            {
                'sentence': "Elon Musk founded Tesla",
                'entity1': {"name": "Elon Musk", "start": 0, "end": 9},
                'entity2': {"name": "Tesla", "start": 16, "end": 21},
                'candidate_relations': ["founded"],
                'examples': examples
            },
            {
                'sentence': "Steve Jobs founded Apple",
                'entity1': {"name": "Steve Jobs", "start": 0, "end": 10},
                'entity2': {"name": "Apple", "start": 18, "end": 23},
                'candidate_relations': ["founded"],
                'examples': examples
            }
        ]
        
        # Execute batch prediction
        results = model.predict_batch(batch_data)
        
        # Verify results
        assert results is not None
        assert isinstance(results, list)
        assert len(results) == len(batch_data)
        
        for i, result in enumerate(results):
            assert result is not None
            assert isinstance(result, dict)
            assert 'relation' in result
            assert 'confidence' in result
            
            print(f"Batch {i+1}: {batch_data[i]['sentence']}")
            print(f"Batch {i+1} Result: {result}")
    
    @pytest.mark.asyncio
    async def test_async_prediction_basic(self):
        """Test async prediction - verify async interface works"""
        model = LLM_ProtoInference()
        
        # Create test case
        entity1 = {"name": "Amazon", "start": 0, "end": 6}
        entity2 = {"name": "AWS", "start": 25, "end": 28}
        
        examples = {
            "provides": [
                {
                    "sentence": "Google provides cloud services",
                    "entity1": {"name": "Google"},
                    "entity2": {"name": "cloud services"}
                }
            ]
        }
        
        sentence = "Amazon provides AWS cloud computing services"
        candidate_relations = ["provides"]
        
        # Execute async prediction
        result = await model.predict_async(
            sentence=sentence,
            entity1=entity1,
            entity2=entity2,
            candidate_relations=candidate_relations,
            examples=examples
        )
        
        # Verify result
        assert result is not None
        assert isinstance(result, dict)
        assert 'relation' in result
        assert 'confidence' in result
        
        print(f"Async test - Input: {sentence}")
        print(f"Async test - Result: {result}")


if __name__ == "__main__":
    # Run tests and print results
    test_instance = TestLLMProtoIntegration()
    
    print("=== LLM_Proto Integration Tests Starting ===")
    
    try:
        test_instance.test_basic_prediction_with_real_api()
        print("✓ Basic prediction with real API test passed")
    except Exception as e:
        print(f"✗ Basic prediction with real API test failed: {e}")
    
    try:
        test_instance.test_simple_prediction_with_mock_fallback()
        print("✓ Simple prediction with mock fallback test passed")
    except Exception as e:
        print(f"✗ Simple prediction with mock fallback test failed: {e}")
    
    try:
        test_instance.test_batch_prediction_basic()
        print("✓ Batch prediction test passed")
    except Exception as e:
        print(f"✗ Batch prediction test failed: {e}")
    
    try:
        asyncio.run(test_instance.test_async_prediction_basic())
        print("✓ Async prediction test passed")
    except Exception as e:
        print(f"✗ Async prediction test failed: {e}")
    
    print("\n=== LLM_Proto Integration Tests Completed ===")