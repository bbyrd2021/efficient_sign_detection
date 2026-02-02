# Contributing to EfficientNet Traffic Sign Detection

Thank you for your interest in contributing to this project! This document provides guidelines for contributing.

## How to Contribute

### Reporting Issues

If you encounter bugs or have feature requests:

1. Check if the issue already exists in the [Issues](https://github.com/bbyrd2021/eff_sign_detection/issues) section
2. If not, create a new issue with:
   - Clear, descriptive title
   - Detailed description of the problem
   - Steps to reproduce (for bugs)
   - Expected vs actual behavior
   - Your environment (OS, Python version, CUDA version, etc.)

### Submitting Pull Requests

1. **Fork the repository**
   ```bash
   git clone https://github.com/bbyrd2021/eff_sign_detection.git
   cd eff_sign_detection
   ```

2. **Create a new branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes**
   - Follow the existing code style
   - Add comments for complex logic
   - Update documentation if needed

4. **Test your changes**
   - Ensure existing functionality still works
   - Test new features thoroughly
   - Run the scripts to verify no errors

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add: Brief description of your changes"
   ```

6. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

7. **Create a Pull Request**
   - Go to the original repository
   - Click "New Pull Request"
   - Provide a clear description of your changes

## Code Style Guidelines

### Python Style

- Follow [PEP 8](https://pep8.org/) style guide
- Use meaningful variable and function names
- Maximum line length: 100 characters (flexible for readability)
- Use docstrings for functions and classes

Example:
```python
def extract_patch_with_expansion(image, bbox, expansion=1.2):
    """
    Extract patch from image with bounding box expansion.

    Args:
        image: PIL Image object
        bbox: Dictionary with xmin, ymin, xmax, ymax
        expansion: Expansion factor (default: 1.2)

    Returns:
        PIL Image: Extracted and resized patch
    """
    # Implementation here
    pass
```

### Documentation

- Update README.md if you add new features
- Add usage examples for new scripts
- Document command-line arguments
- Include inline comments for complex logic

### Commit Messages

Use clear, descriptive commit messages:
- `Add: New feature or file`
- `Fix: Bug fix description`
- `Update: Changes to existing functionality`
- `Docs: Documentation updates`
- `Refactor: Code restructuring`

## Areas for Contribution

We welcome contributions in the following areas:

### 1. Model Improvements
- Experiment with different EfficientNet variants (B3, B4, etc.)
- Implement MobileNet alternatives
- Add ensemble methods
- Optimize hyperparameters

### 2. Data Augmentation
- Advanced augmentation strategies
- Synthetic data generation
- Better handling of rare classes
- Occlusion simulation

### 3. Speed Limit Recognition
- OCR module for speed limit digits
- Multi-stage classification pipeline
- Separate speed value extraction

### 4. Integration
- YOLOPX detection integration
- Real-time inference pipeline
- Batch processing utilities
- Video processing support

### 5. Evaluation & Analysis
- Additional metrics and visualizations
- Error analysis tools
- Cross-validation utilities
- Benchmark comparisons

### 6. Documentation
- Tutorial notebooks
- Additional usage examples
- Architecture diagrams
- Performance benchmarks

### 7. Testing
- Unit tests for data processing
- Integration tests for training pipeline
- Validation scripts
- CI/CD improvements

## Development Setup

1. **Install development dependencies**
   ```bash
   pip install -r requirements.txt
   pip install flake8 pytest black
   ```

2. **Code formatting (optional)**
   ```bash
   black train.py evaluate.py demo.py
   ```

3. **Linting (optional)**
   ```bash
   flake8 train.py evaluate.py demo.py
   ```

## Questions?

If you have questions about contributing:
- Open an issue with the "question" label
- Contact the maintainer: [blbyrd@aggies.ncat.edu]

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the code, not the person
- Help create a positive learning environment

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

Thank you for helping improve this project!
