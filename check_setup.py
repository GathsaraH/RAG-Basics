"""
Quick setup verification script
Checks if all dependencies are installed correctly
"""

import sys

def check_dependency(name, import_name=None):
    """Check if a dependency can be imported."""
    if import_name is None:
        import_name = name
    
    try:
        __import__(import_name)
        print(f"✓ {name} - OK")
        return True
    except ImportError as e:
        print(f"✗ {name} - MISSING")
        print(f"  Error: {e}")
        return False

def check_file(path):
    """Check if a file exists."""
    from pathlib import Path
    file_path = Path(path)
    if file_path.exists():
        print(f"✓ {path} - Found")
        return True
    else:
        print(f"✗ {path} - Missing")
        return False

def main():
    print("=" * 60)
    print("RAG Basics - Setup Verification")
    print("=" * 60)
    
    print("\n1. Checking Python Dependencies:")
    print("-" * 60)
    
    dependencies = [
        ("numpy", "numpy"),
        ("sentence-transformers", "sentence_transformers"),
        ("transformers", "transformers"),
        ("faiss-cpu", "faiss"),
        ("openai", "openai"),
        ("python-dotenv", "dotenv"),
    ]
    
    all_ok = True
    for name, import_name in dependencies:
        if not check_dependency(name, import_name):
            all_ok = False
    
    print("\n2. Checking Required Files:")
    print("-" * 60)
    
    required_files = [
        "mini_rag.py",
        "test_rag.py",
        "requirements.txt",
        "documents/employee_handbook.txt",
        "documents/faq.txt",
        "documents/tech_blog.txt",
    ]
    
    for file_path in required_files:
        if not check_file(file_path):
            all_ok = False
    
    print("\n3. Checking OpenAI API Key:")
    print("-" * 60)
    
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        print(f"✓ OPENAI_API_KEY - Found (length: {len(api_key)})")
    else:
        print("✗ OPENAI_API_KEY - Not set")
        print("  Set it as environment variable or in .env file")
        all_ok = False
    
    print("\n" + "=" * 60)
    if all_ok:
        print("✓ All checks passed! You're ready to run the RAG system.")
        print("\nNext steps:")
        print("  1. Run: python mini_rag.py")
        print("  2. Or run tests: python test_rag.py")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        print("\nTo install missing dependencies:")
        print("  pip install -r requirements.txt")
    print("=" * 60)

if __name__ == "__main__":
    main()

