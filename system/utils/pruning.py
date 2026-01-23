import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

def apply_structured_pruning(model, amount=0.3):
    """Applies L1 structured pruning to the FedAvgCNN model."""
    prune.ln_structured(model.conv1[0], name="weight", amount=amount, n=1, dim=0)
    prune.ln_structured(model.conv2[0], name="weight", amount=amount, n=1, dim=0)
    prune.ln_structured(model.fc1[0], name="weight", amount=amount, n=1, dim=0)
    print(f"Structured pruning (amount={amount}) applied.")

def remove_pruning_masks(model):
    """Makes the pruning permanent by removing the re-parametrization."""
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)) and prune.is_pruned(module):
            prune.remove(module, "weight")

def shrink_and_rebuild_model(model):
    """
    Physically shrinks the FedAvgCNN model architecture. This final version
    is device-aware for all newly created layers.
    """
    
    def get_keep_indices(layer, dim=0):
        if not hasattr(layer, 'weight'):
            return list(range(layer.in_features if dim==1 else layer.out_features))
        W = layer.weight.detach()
        return [i for i in range(W.shape[dim]) if not torch.all(W.select(dim, i) == 0)]

    # Get the device from the model to ensure all new layers are on the same device
    device = next(model.parameters()).device

    # 1. Shrink conv1
    old_conv1 = model.conv1[0]
    kept_filters_conv1 = get_keep_indices(old_conv1, dim=0)
    new_conv1 = nn.Conv2d(
        in_channels=old_conv1.in_channels, out_channels=len(kept_filters_conv1),
        kernel_size=old_conv1.kernel_size, stride=old_conv1.stride,
        padding=old_conv1.padding, bias=(old_conv1.bias is not None)
    ).to(device)  # <-- ADDED .to(device)
    new_conv1.weight.data = old_conv1.weight.data[kept_filters_conv1].clone()
    if old_conv1.bias is not None:
        new_conv1.bias.data = old_conv1.bias.data[kept_filters_conv1].clone()
    model.conv1 = nn.Sequential(new_conv1, *model.conv1[1:])

    # 2. Shrink conv2
    old_conv2 = model.conv2[0]
    kept_filters_conv2 = get_keep_indices(old_conv2, dim=0)
    new_conv2 = nn.Conv2d(
        in_channels=len(kept_filters_conv1), out_channels=len(kept_filters_conv2),
        kernel_size=old_conv2.kernel_size, stride=old_conv2.stride,
        padding=old_conv2.padding, bias=(old_conv2.bias is not None)
    ).to(device)  # <-- ADDED .to(device)
    new_conv2.weight.data = old_conv2.weight.data[kept_filters_conv2][:, kept_filters_conv1].clone()
    if old_conv2.bias is not None:
        new_conv2.bias.data = old_conv2.bias.data[kept_filters_conv2].clone()
    model.conv2 = nn.Sequential(new_conv2, *model.conv2[1:])

    # 3. Dynamically calculate the new input dimension for the first FC layer
    with torch.no_grad():
        dummy_input = torch.randn(1, 1, 28, 28, device=device)
        conv_output = model.conv2(model.conv1(dummy_input))
        new_fc1_in_features = conv_output.flatten(1).shape[1]
    print(f"Recalculated input features for FC layers: {new_fc1_in_features}")

    # 4. Rebuild fc1 with new dimensions and re-initialize its weights
    old_fc1 = model.fc1[0]
    kept_neurons_fc1 = get_keep_indices(old_fc1, dim=0)
    new_fc1 = nn.Linear(
        in_features=new_fc1_in_features, 
        out_features=len(kept_neurons_fc1),
        bias=(old_fc1.bias is not None)
    ).to(device)  # <-- ADDED .to(device)
    model.fc1 = nn.Sequential(new_fc1, *model.fc1[1:])

    # 5. Shrink the final layer if it's a Linear layer
    old_fc = model.fc
    if isinstance(old_fc, nn.Linear):
        print("Shrinking final nn.Linear layer.")
        new_fc = nn.Linear(len(kept_neurons_fc1), old_fc.out_features, bias=(old_fc.bias is not None)).to(device) # <-- ADDED .to(device)
        new_fc.weight.data = old_fc.weight.data[:, kept_neurons_fc1].clone()
        if old_fc.bias is not None:
            new_fc.bias.data = old_fc.bias.data.clone()
        model.fc = new_fc
    else:
        print(f"Final layer is of type {type(old_fc).__name__}, not nn.Linear. Skipping shrink.")
    
    # --- ADD A MAP OF KEPT INDICES TO RETURN ---
    pruning_map = {
        'conv1_filters': kept_filters_conv1,
        'conv2_filters': kept_filters_conv2,
        'fc1_neurons': kept_neurons_fc1
    }
    
    print("📉 Model rebuilt and physically shrunk.")
    return model, pruning_map # <-- RETURN THE MAP

