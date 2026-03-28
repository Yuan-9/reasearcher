"""
HCRP Model Integration Test
This is a simple integration test for the HCRP relationship extraction model.
It tests the end-to-end functionality without any mocking.
"""

import os
import sys
import json


from backend.models.HCRP.inference import HCRPInference


def test_hcrp_basic_integration():
    """
    Basic integration test for HCRP model.
    This test creates a simple input and runs the model to see the output.
    """
    print("=== HCRP Integration Test Starting ===")
    
    # Initialize HCRP inference with model directory
    model_dir = "backend/models/HCRP"
    
    try:
        print(f"Initializing HCRP inference with model directory: {model_dir}")
        hcrp_inference = HCRPInference(model_dir=model_dir, device='cuda')
        print("HCRP inference initialized successfully")
        
        # Create test input data
        test_sentence = "Barack Obama was born in Hawaii and served as the 44th President of the United States."
        
        # Define entities
        entity1 = hcrp_inference.create_entity("Barack Obama", start=0, end=2)
        entity2 = hcrp_inference.create_entity("United States", start=12, end=14)
        
        # Define candidate relations (some common relations from the pid2name mapping)
        candidate_relations = [
            "place of birth",  # P19
            "country of citizenship",  # P27  
            "occupation",  # P106
            "position held",  # P39
            "member of",  # P463
        ]
        
        # Create example data for few-shot learning
        examples = {
            "place of birth": [
                hcrp_inference.create_example(
                    "Albert Einstein was born in Ulm, Germany.",
                    hcrp_inference.create_entity("Albert Einstein"),
                    hcrp_inference.create_entity("Ulm")
                ),
                hcrp_inference.create_example(
                    "Marie Curie was born in Warsaw, Poland.",
                    hcrp_inference.create_entity("Marie Curie"),
                    hcrp_inference.create_entity("Warsaw")
                )
            ],
            "country of citizenship": [
                hcrp_inference.create_example(
                    "Angela Merkel is a German politician.",
                    hcrp_inference.create_entity("Angela Merkel"),
                    hcrp_inference.create_entity("Germany")
                ),
                hcrp_inference.create_example(
                    "Emmanuel Macron is the President of France.",
                    hcrp_inference.create_entity("Emmanuel Macron"),
                    hcrp_inference.create_entity("France")
                )
            ],
            "occupation": [
                hcrp_inference.create_example(
                    "Steve Jobs was the CEO of Apple.",
                    hcrp_inference.create_entity("Steve Jobs"),
                    hcrp_inference.create_entity("CEO")
                ),
                hcrp_inference.create_example(
                    "Bill Gates founded Microsoft.",
                    hcrp_inference.create_entity("Bill Gates"),
                    hcrp_inference.create_entity("founder")
                )
            ],
            "position held": [
                hcrp_inference.create_example(
                    "Joe Biden is the President of the United States.",
                    hcrp_inference.create_entity("Joe Biden"),
                    hcrp_inference.create_entity("President")
                ),
                hcrp_inference.create_example(
                    "Justin Trudeau is the Prime Minister of Canada.",
                    hcrp_inference.create_entity("Justin Trudeau"),
                    hcrp_inference.create_entity("Prime Minister")
                )
            ],
            "member of": [
                hcrp_inference.create_example(
                    "Nancy Pelosi is a member of the Democratic Party.",
                    hcrp_inference.create_entity("Nancy Pelosi"),
                    hcrp_inference.create_entity("Democratic Party")
                ),
                hcrp_inference.create_example(
                    "Mitch McConnell is a member of the Republican Party.",
                    hcrp_inference.create_entity("Mitch McConnell"),
                    hcrp_inference.create_entity("Republican Party")
                )
            ]
        }
        
        print(f"Test sentence: {test_sentence}")
        print(f"Entity 1: {entity1}")
        print(f"Entity 2: {entity2}")
        print(f"Candidate relations: {candidate_relations}")
        print(f"Number of examples per relation: {[len(examples[rel]) for rel in candidate_relations]}")
        
        # Run prediction
        print("\n=== Running HCRP Prediction ===")
        result = hcrp_inference.predict_relation(
            sentence=test_sentence,
            candidate_relations=candidate_relations,
            examples=examples,
            entity1=entity1,
            entity2=entity2
        )
        
        print("\n=== Prediction Results ===")
        print(f"Predicted relation: {result['relation']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Entity 1: {result['entity1']}")
        print(f"Entity 2: {result['entity2']}")
        print(f"Original sentence: {result['sentence']}")
        
        print("\n=== HCRP Integration Test Completed Successfully ===")
        
    except Exception as e:
        print(f"Error during HCRP integration test: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        raise


def test_hcrp_batch_integration():
    """
    Batch integration test for HCRP model.
    Tests multiple predictions in one batch.
    """
    print("\n=== HCRP Batch Integration Test Starting ===")
    
    model_dir = "backend/models/HCRP"
    
    try:
        hcrp_inference = HCRPInference(model_dir=model_dir, device='cuda')
        
        # Create batch test data
        batch_data = [
            {
                'sentence': 'Albert Einstein developed the theory of relativity.',
                'candidate_relations': ['occupation', 'field of work', 'known for'],
                'examples': {
                    'occupation': [
                        hcrp_inference.create_example('Marie Curie was a physicist.', 
                                                    hcrp_inference.create_entity('Marie Curie'), 
                                                    hcrp_inference.create_entity('physicist'))
                    ],
                    'field of work': [
                        hcrp_inference.create_example('Isaac Newton worked in physics.',
                                                    hcrp_inference.create_entity('Isaac Newton'),
                                                    hcrp_inference.create_entity('physics'))
                    ],
                    'known for': [
                        hcrp_inference.create_example('Galileo is known for astronomy.',
                                                    hcrp_inference.create_entity('Galileo'),
                                                    hcrp_inference.create_entity('astronomy'))
                    ]
                },
                'entity1': hcrp_inference.create_entity('Albert Einstein'),
                'entity2': hcrp_inference.create_entity('theory of relativity')
            },
            {
                'sentence': 'The Eiffel Tower is located in Paris, France.',
                'candidate_relations': ['location', 'country', 'city'],
                'examples': {
                    'location': [
                        hcrp_inference.create_example('The Statue of Liberty is in New York.',
                                                    hcrp_inference.create_entity('Statue of Liberty'),
                                                    hcrp_inference.create_entity('New York'))
                    ],
                    'country': [
                        hcrp_inference.create_example('Big Ben is in the United Kingdom.',
                                                    hcrp_inference.create_entity('Big Ben'),
                                                    hcrp_inference.create_entity('United Kingdom'))
                    ],
                    'city': [
                        hcrp_inference.create_example('The Colosseum is in Rome.',
                                                    hcrp_inference.create_entity('Colosseum'),
                                                    hcrp_inference.create_entity('Rome'))
                    ]
                },
                'entity1': hcrp_inference.create_entity('Eiffel Tower'),
                'entity2': hcrp_inference.create_entity('Paris')
            }
        ]
        
        print(f"Running batch prediction with {len(batch_data)} items")
        
        # Run batch prediction
        results = hcrp_inference.predict_batch(batch_data)
        
        print("\n=== Batch Prediction Results ===")
        for i, result in enumerate(results):
            print(f"\nResult {i+1}:")
            print(f"  Sentence: {result['sentence']}")
            print(f"  Predicted relation: {result['relation']}")
            print(f"  Confidence: {result['confidence']}")
            print(f"  Entity 1: {result['entity1']['name']}")
            print(f"  Entity 2: {result['entity2']['name']}")
        
        print("\n=== HCRP Batch Integration Test Completed Successfully ===")
        
    except Exception as e:
        print(f"Error during HCRP batch integration test: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    """Run the integration tests"""
    try:
        test_hcrp_basic_integration()
        test_hcrp_batch_integration()
        print("\n🎉 All HCRP integration tests passed!")
    except Exception as e:
        print(f"\n❌ Integration tests failed: {str(e)}")
        sys.exit(1)