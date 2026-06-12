import os

def print_instructions():
    print("=" * 60)
    print("SMPL-X Neutral Model Weights Download Instructions")
    print("=" * 60)
    print("To use the real SMPL-X body mesh, you must download the neutral model weights:")
    print("1. Register for an account at: https://smpl-x.is.tue.mpg.de")
    print("2. Navigate to the 'Downloads' section.")
    print("3. Download the 'SMPL-X Model' package (v1.1 or latest).")
    print("4. Extract the package and locate the neutral model weights:")
    print("   - SMPLX_NEUTRAL.npz or SMPLX_NEUTRAL.pkl")
    print("5. Place the file at the following path in your project:")
    print(f"   models/smplx/SMPLX_NEUTRAL.npz")
    print("\nThe expected folder structure is:")
    print("verto/")
    print("└── models/")
    print("    └── smplx/")
    print("        ├── SMPLX_NEUTRAL.npz")
    print("        ├── SMPLX_MALE.npz (Optional)")
    print("        └── SMPLX_FEMALE.npz (Optional)")
    print("=" * 60)

if __name__ == "__main__":
    # Ensure directory exists in the correct project path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_dir = os.path.join(base_dir, "models", "smplx")
    os.makedirs(target_dir, exist_ok=True)
    print_instructions()
