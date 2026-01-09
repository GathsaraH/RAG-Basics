"""
Test script for Mini-RAG System
Tests the system with 5 questions and evaluates performance
"""

import os
from mini_rag import MiniRAG
import json

# Test questions covering different aspects
TEST_QUESTIONS = [
    {
        "question": "What is the company's refund policy?",
        "expected_source": "faq",
        "category": "FAQ - General"
    },
    {
        "question": "How many sick days do employees get per year?",
        "expected_source": "handbook",
        "category": "Handbook - Leave Policies"
    },
    {
        "question": "What are the different types of machine learning?",
        "expected_source": "blog",
        "category": "Blog - Technical Content"
    },
    {
        "question": "What is the standard working hours per week?",
        "expected_source": "handbook",
        "category": "Handbook - Work Schedule"
    },
    {
        "question": "How often is the software updated?",
        "expected_source": "faq",
        "category": "FAQ - Product Questions"
    }
]


def test_rag_system(chunking_mode="fixed", use_reranking=False):
    """Test the RAG system with predefined questions."""
    
    print("=" * 80)
    print(f"Testing Mini-RAG System")
    print(f"Chunking Mode: {chunking_mode}")
    print(f"Reranking: {'Enabled' if use_reranking else 'Disabled'}")
    print("=" * 80)
    
    # Build RAG system
    rag = MiniRAG(
        documents_dir="documents",
        chunking_mode=chunking_mode,
        use_reranking=use_reranking,
        top_k=5
    )
    
    try:
        rag.build()
    except Exception as e:
        print(f"Error building RAG system: {e}")
        return None
    
    # Test each question
    results = []
    
    for i, test_case in enumerate(TEST_QUESTIONS, 1):
        print(f"\n{'='*80}")
        print(f"Test {i}/{len(TEST_QUESTIONS)}: {test_case['category']}")
        print(f"Question: {test_case['question']}")
        print("-" * 80)
        
        try:
            result = rag.query(test_case['question'])
            
            # Check if expected source was retrieved
            retrieved_sources = [chunk[0]['filename'] for chunk in result['retrieved_chunks']]
            source_found = any(test_case['expected_source'] in source.lower() for source in retrieved_sources)
            
            test_result = {
                "test_number": i,
                "question": test_case['question'],
                "expected_source": test_case['expected_source'],
                "category": test_case['category'],
                "answer": result['answer'],
                "retrieved_sources": retrieved_sources,
                "source_found": source_found,
                "num_chunks_retrieved": result['num_chunks'],
                "success": source_found and len(result['answer']) > 50  # Answer should be substantial
            }
            
            results.append(test_result)
            
            print(f"\n✓ Answer Generated")
            print(f"  Sources retrieved: {', '.join(retrieved_sources)}")
            print(f"  Expected source found: {'✓ Yes' if source_found else '✗ No'}")
            print(f"  Answer length: {len(result['answer'])} characters")
            
        except Exception as e:
            print(f"✗ Error processing question: {e}")
            results.append({
                "test_number": i,
                "question": test_case['question'],
                "error": str(e),
                "success": False
            })
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    successful_tests = sum(1 for r in results if r.get('success', False))
    total_tests = len(results)
    
    print(f"\nTotal Tests: {total_tests}")
    print(f"Successful: {successful_tests}")
    print(f"Failed: {total_tests - successful_tests}")
    print(f"Success Rate: {successful_tests/total_tests*100:.1f}%")
    
    # Detailed results
    print("\n" + "-" * 80)
    print("DETAILED RESULTS:")
    print("-" * 80)
    
    for result in results:
        status = "✓ PASS" if result.get('success', False) else "✗ FAIL"
        print(f"\n{status} - Test {result['test_number']}: {result['question']}")
        if 'error' in result:
            print(f"  Error: {result['error']}")
        else:
            print(f"  Expected source: {result['expected_source']}")
            print(f"  Sources found: {', '.join(result['retrieved_sources'])}")
            print(f"  Source match: {'✓ Yes' if result.get('source_found', False) else '✗ No'}")
            print(f"  Answer preview: {result['answer'][:150]}...")
    
    # Save results to file
    results_file = f"test_results_{chunking_mode}{'_rerank' if use_reranking else ''}.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            "configuration": {
                "chunking_mode": chunking_mode,
                "reranking": use_reranking
            },
            "summary": {
                "total_tests": total_tests,
                "successful": successful_tests,
                "failed": total_tests - successful_tests,
                "success_rate": successful_tests/total_tests*100 if total_tests > 0 else 0
            },
            "results": results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Results saved to: {results_file}")
    
    return results


def main():
    """Run tests with different configurations."""
    
    print("Mini-RAG System Testing")
    print("=" * 80)
    
    # Test 1: Fixed chunking without reranking
    print("\n\n[CONFIGURATION 1: Fixed Chunking, No Reranking]")
    test_rag_system(chunking_mode="fixed", use_reranking=False)
    
    # Test 2: Header-aware chunking without reranking
    print("\n\n[CONFIGURATION 2: Header-Aware Chunking, No Reranking]")
    test_rag_system(chunking_mode="header-aware", use_reranking=False)
    
    # Test 3: Fixed chunking with reranking (stretch goal)
    print("\n\n[CONFIGURATION 3: Fixed Chunking, With Reranking - STRETCH GOAL]")
    test_rag_system(chunking_mode="fixed", use_reranking=True)
    
    print("\n" + "=" * 80)
    print("All tests completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()

