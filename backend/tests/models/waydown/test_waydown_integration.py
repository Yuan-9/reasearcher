# -*- coding: utf-8 -*-
"""
Integration test for Waydown module
This test provides end-to-end testing without mocking,
showing input and output for verification.
"""

import json
import pytest
from models.Waydown.waydown_inference import WaydownInference


def create_test_episode():
    """Create a simple test episode for integration testing"""
    return {
        "meta_test": {
            "tokens": ["the", "protein", "interacts", "with", "the", "gene"],
            "h": ["protein", "C123456", [[1]]],
            "t": ["gene", "C654321", [[5]]]
        },
        "relation": [
            "interacts_with",
            "regulates",
            "binds_to",
            "activates",
            "inhibits"
        ],
        "meta_train": [
            [{
                "tokens": ["protein", "A", "binds", "to", "gene", "B"],
                "h": ["protein A", "C111111", [[0, 1]]],
                "t": ["gene B", "C222222", [[4, 5]]]
            }],
            [{
                "tokens": ["protein", "C", "activates", "gene", "D"],
                "h": ["protein C", "C333333", [[0, 1]]],
                "t": ["gene D", "C444444", [[3, 4]]]
            }],
            [{
                "tokens": ["protein", "E", "inhibits", "gene", "F"],
                "h": ["protein E", "C555555", [[0, 1]]],
                "t": ["gene F", "C666666", [[3, 4]]]
            }],
            [{
                "tokens": ["protein", "G", "regulates", "gene", "H"],
                "h": ["protein G", "C777777", [[0, 1]]],
                "t": ["gene H", "C888888", [[3, 4]]]
            }],
            [{
                "tokens": ["protein", "I", "interacts", "with", "gene", "J"],
                "h": ["protein I", "C999999", [[0, 1]]],
                "t": ["gene J", "C000000", [[3, 4, 5]]]
            }]
        ]
    }


def test_waydown_basic_integration():
    """
    Basic integration test for WaydownInference
    This test shows input and output without asserting specific results
    """
    print("\n=== Waydown Integration Test Started ===")
    
    # Create test data
    test_episode = create_test_episode()
    print(f"\nInput episode structure:")
    print(f"- meta_test tokens: {test_episode['meta_test']['tokens']}")
    print(f"- head entity: {test_episode['meta_test']['h'][0]}")
    print(f"- tail entity: {test_episode['meta_test']['t'][0]}")
    print(f"- available relations: {test_episode['relation']}")
    print(f"- training samples count: {len(test_episode['meta_train'])}")
    
    # Initialize WaydownInference with VolcEngine chatbot
    print("\nInitializing WaydownInference with VolcEngine chatbot...")
    inference = WaydownInference(
        chatbot_type="volcengine",
        chatbot_config={
            "api_key": "3dc39958-fb09-4d9b-82ea-ad7fc6fc02be",
            "model": "deepseek-v3-1-terminus",
            "base_url": "https://ark.cn-beijing.volces.com/api/v3"
        },
        m=2  # Convert to 2-way
    )
    
    print("\nRunning prediction...")
    try:
        # Run prediction
        result = inference.predict(test_episode, is_pubmed=True)
        
        print(f"\nPrediction completed successfully!")
        print(f"Output structure:")
        print(f"- meta_test preserved: {'meta_test' in result}")
        print(f"- relations count: {len(result.get('relation', []))}")
        print(f"- training samples count: {len(result.get('meta_train', []))}")
        print(f"- back_map provided: {'back_map' in result}")
        
        # Print the actual output
        print(f"\nActual output:")
        print(f"Relations: {result.get('relation', [])}")
        print(f"Back map: {result.get('back_map', [])}")
        
        # Verify basic structure
        assert 'meta_test' in result, "meta_test should be preserved"
        assert 'relation' in result, "relation should be present"
        assert 'meta_train' in result, "meta_train should be present"
        assert 'back_map' in result, "back_map should be present"
        
        print(f"\n✓ All basic assertions passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        raise
    
    print("\n=== Integration Test Completed ===")


def test_waydown_batch_integration():
    """
    Batch integration test for WaydownInference
    This test shows batch processing without asserting specific results
    """
    print("\n=== Waydown Batch Integration Test Started ===")
    
    # Create multiple test episodes
    episodes = [create_test_episode() for _ in range(3)]
    print(f"\nCreated {len(episodes)} test episodes")
    
    # Initialize WaydownInference with VolcEngine chatbot
    print("\nInitializing WaydownInference for batch processing...")
    inference = WaydownInference(
        chatbot_type="volcengine",
        chatbot_config={
            "api_key": "3dc39958-fb09-4d9b-82ea-ad7fc6fc02be",
            "model": "deepseek-v3-1-terminus",
            "base_url": "https://ark.cn-beijing.volces.com/api/v3"
        },
        m=2,
        max_concurrent=2
    )
    
    print("\nRunning batch prediction...")
    try:
        # Run batch prediction
        results = inference.predict_batch(episodes, is_pubmed=True)
        
        print(f"\nBatch prediction completed successfully!")
        print(f"Results count: {len(results)}")
        
        # Print summary of results
        for i, result in enumerate(results):
            print(f"\nEpisode {i + 1}:")
            print(f"  - Relations: {result.get('relation', [])}")
            print(f"  - Training samples: {len(result.get('meta_train', []))}")
            print(f"  - Back map: {result.get('back_map', [])}")
        
        # Verify basic structure
        assert len(results) == len(episodes), "Should have same number of results as input episodes"
        
        for i, result in enumerate(results):
            assert 'meta_test' in result, f"Episode {i+1}: meta_test should be preserved"
            assert 'relation' in result, f"Episode {i+1}: relation should be present"
            assert 'meta_train' in result, f"Episode {i+1}: meta_train should be present"
            assert 'back_map' in result, f"Episode {i+1}: back_map should be present"
        
        print(f"\n✓ All batch assertions passed!")
        
    except Exception as e:
        print(f"\n✗ Batch test failed with error: {e}")
        raise
    
    print("\n=== Batch Integration Test Completed ===")


def test_waydown_data_loading():
    """
    Test data loading functionality
    """
    print("\n=== Waydown Data Loading Test Started ===")
    
    # Create a temporary test file
    test_data = [create_test_episode() for _ in range(2)]
    test_file = "test_temp_data.json"
    
    try:
        # Save test data to file
        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, indent=2)
        
        print(f"\nCreated test file: {test_file}")
        print(f"Data contains {len(test_data)} episodes")
        
        # Initialize WaydownInference
        inference = WaydownInference(
            chatbot_type="volcengine",
            chatbot_config={
                "api_key": "3dc39958-fb09-4d9b-82ea-ad7fc6fc02be",
                "model": "deepseek-v3-1-terminus",
                "base_url": "https://ark.cn-beijing.volces.com/api/v3"
            }
        )
        
        # Load data from file
        loaded_data = inference.load_data_from_file(test_file)
        
        print(f"\nData loaded successfully!")
        print(f"Loaded {len(loaded_data)} episodes")
        
        # Verify loaded data
        assert len(loaded_data) == len(test_data), "Should load same number of episodes"
        assert isinstance(loaded_data, list), "Loaded data should be a list"
        
        print(f"\n✓ Data loading test passed!")
        
    except Exception as e:
        print(f"\n✗ Data loading test failed with error: {e}")
        raise
    
    finally:
        # Clean up
        import os
        if os.path.exists(test_file):
            os.remove(test_file)
            print(f"\nCleaned up test file: {test_file}")
    
    print("\n=== Data Loading Test Completed ===")


if __name__ == "__main__":
    # Run tests directly
    test_waydown_basic_integration()
    test_waydown_batch_integration()
    test_waydown_data_loading()
    print("\n🎉 All integration tests completed successfully!")