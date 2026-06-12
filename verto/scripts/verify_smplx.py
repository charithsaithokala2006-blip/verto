import os
import sys

def check():
    results = {}
    
    # 1. Check smplx library installed
    try:
        import smplx
        ver = getattr(smplx, '__version__', 'installed (no __version__ attribute)')
        results['library'] = f"OK — version {ver}"
    except ImportError:
        results['library'] = "MISSING — run: pip install smplx"
    
    # 2. Check torch installed (smplx needs it)
    try:
        import torch
        results['torch'] = f"OK — version {torch.__version__}, CUDA: {torch.cuda.is_available()}"
    except ImportError:
        results['torch'] = "MISSING — run: pip install torch --index-url https://download.pytorch.org/whl/cpu"
    
    # 3. Check model weights
    weight_paths = [
        'models/smplx/SMPLX_NEUTRAL.npz',
        'models/smplx/SMPLX_NEUTRAL.pkl',
        '../models/smplx/SMPLX_NEUTRAL.npz',
    ]
    # Check absolute paths relative to current script directory and standard Cwd as well
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    expanded_paths = []
    for p in weight_paths:
        if os.path.isabs(p):
            expanded_paths.append(p)
        else:
            expanded_paths.append(os.path.join(base_dir, p))
            expanded_paths.append(os.path.join(os.getcwd(), p))
            
    found = [p for p in expanded_paths if os.path.exists(p)]
    if found:
        size_mb = os.path.getsize(found[0]) / (1024*1024)
        results['weights'] = f"OK — found at {found[0]} ({size_mb:.1f} MB)"
    else:
        results['weights'] = """MISSING
        
    To fix:
    1. Go to: https://smpl-x.is.tue.mpg.de/
    2. Register (free, takes 2 minutes)
    3. Download: SMPL-X (version 1.1)
    4. Extract and place files at: verto/models/smplx/
    
    Required file: SMPLX_NEUTRAL.npz (or SMPLX_NEUTRAL.pkl)
    Size should be: ~700MB for npz, ~1.5GB for pkl
    """
    
    # 4. If weights exist, try running a forward pass
    if found:
        try:
            import smplx, torch
            # Initialize using the folder containing the model file
            model = smplx.create(
                os.path.dirname(found[0]),
                model_type='smplx',
                gender='neutral',
                use_pca=False,
                batch_size=1
            )
            beta = torch.zeros(1, 10)
            with torch.no_grad():
                output = model(betas=beta, return_verts=True)
            v = output.vertices.shape
            results['forward_pass'] = f"OK — output vertices: {v} (expected [1, 10475, 3])"
        except Exception as e:
            results['forward_pass'] = f"FAILED — {e}"
    
    # Report
    print("\n=== VERTO SMPL-X Diagnostic ===\n")
    all_ok = True
    for key, val in results.items():
        is_ok = val.startswith("OK")
        status = "[OK]" if is_ok else "[FAIL]"
        if not is_ok:
            all_ok = False
        print(f"{status} {key}: {val}\n")
    
    if all_ok:
        print("All checks passed. SMPL-X is ready.")
    else:
        print("Fix the issues above before running the server.")
    
    return all_ok

if __name__ == '__main__':
    sys.exit(0 if check() else 1)
