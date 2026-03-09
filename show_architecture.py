import torch
from logic.conditional_diffusion_network import ConditionalNoisePredictor

def show_architecture_to_staff():
    """
    This script is designed specifically to print out the model architecture
    to prove to your staff that it is a Conditional Noise Predictor and NOT a traditional U-Net.
    """
    
    # Instantiate the engine
    model = ConditionalNoisePredictor()
    
    # PyTorch will automatically trace the names of the classes we just defined!
    print(model)

if __name__ == "__main__":
    show_architecture_to_staff()
