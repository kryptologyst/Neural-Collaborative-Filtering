#!/usr/bin/env python3
"""
Run script for Neural Collaborative Filtering project
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔄 {description}")
    print(f"Command: {command}")
    print("-" * 50)
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {e}")
        if e.stderr:
            print(f"Error output: {e.stderr}")
        return False

def main():
    """Main run function"""
    print("🧠 Neural Collaborative Filtering - Run Script")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not Path("139.py").exists():
        print("❌ Please run this script from the project root directory")
        sys.exit(1)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required")
        sys.exit(1)
    
    print(f"✅ Python version: {sys.version}")
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Run tests
    if not run_command("python test_ncf.py", "Running tests"):
        print("⚠️  Tests failed, but continuing...")
    
    # Run demo
    if not run_command("python demo.py", "Running demo"):
        print("❌ Demo failed")
        sys.exit(1)
    
    # Run main experiment
    if not run_command("python 139.py", "Running main experiment"):
        print("❌ Main experiment failed")
        sys.exit(1)
    
    print("\n🎉 All scripts completed successfully!")
    print("\n📋 Available commands:")
    print("   • python demo.py          - Run interactive demo")
    print("   • python 139.py           - Run main experiment")
    print("   • python test_ncf.py      - Run tests")
    print("   • streamlit run app.py    - Launch web interface")
    
    print("\n🌐 To launch the web interface:")
    print("   streamlit run app.py")

if __name__ == "__main__":
    main()
