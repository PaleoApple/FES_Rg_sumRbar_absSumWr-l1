import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

def plot_fes_axis(ax, x, y, bins=60, sigma=1.0, temp=300.0, cmap='jet', vmax=5.0):
    """
    Calculates and plots a 2D Free Energy Surface on a given matplotlib axis.
    
    Parameters:
    -----------
    ax : matplotlib.axes.Axes
        The axis to plot on.
    x, y : array-like
        The coordinate data arrays per frame.
    bins : int
        Number of bins for the 2D histogram.
    sigma : float
        Standard deviation for Gaussian smoothing kernel.
    temp : float
        Temperature in Kelvin for thermal energy (kT) calculation.
    cmap : str
        Colormap for the contour plot.
    vmax : float
        Maximum free energy cut-off (kcal/mol) to show on the colorbar scale.
    """
    # 1. Compute 2D Histogram counts
    counts, xedges, yedges = np.histogram2d(x, y, bins=bins)
    
    # 2. Convert counts to probability distribution
    prob = counts / np.sum(counts)
    
    # Handle zeros before log by setting them to a tiny value 
    # (or masking them out post-calculation)
    prob = np.clip(prob, 1e-10, None)
    
    # 3. Calculate Free Energy: G = -kT * ln(P)
    # Gas constant R = 0.0019872041 kcal/(mol*K)
    kT = 0.0019872041 * temp
    fes = -kT * np.log(prob)
    
    # Normalize baseline so global minimum is exactly 0 kcal/mol
    fes -= np.min(fes)
    
    # 4. Optional: Smooth the surface for cleaner contour lines
    if sigma > 0:
        fes = gaussian_filter(fes, sigma=sigma)
    
    # Find bin centers for plotting
    x_centers = 0.5 * (xedges[:-1] + xedges[1:])
    y_centers = 0.5 * (yedges[:-1] + yedges[1:])
    
    # 5. Generate Contour Plot
    # Transpose FES matrix because np.histogram2d maps x to rows and y to columns
    levels = np.linspace(0, vmax, 21)
    contour = ax.contourf(x_centers, y_centers, fes.T, levels=levels, cmap=cmap, extend='max')
    
    # Add subtle thin lines between contour steps
    ax.contour(x_centers, y_centers, fes.T, levels=levels, colors='black', alpha=0.1, linewidths=0.5)
    
    return contour

def main():
    # --- CONFIGURATION ---
    input_file = "fes_coordinates_combined.npz"
    temperature = 300.0 # Kelvin
    energy_cutoff = 6.0 # Max kcal/mol to display on color scale
    

    # Load coordinates
    print(f"Loading coordinates from {input_file}...")
    data = np.load(input_file)
    rg = data['rg']
    sum_rbar = data['sum_rbar']
    sum_wr = data['sum_wr_l1']
    
    # Set up a clean 1x2 grid figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 5.5), sharex=False)
    
    # --- PLOT 1: Rg vs Sum Rbar ---
    print("Generating FES: Rg vs Sum(Rbar)...")
    c1 = plot_fes_axis(ax1, rg, sum_rbar, bins=65, sigma=1.2, temp=temperature, vmax=energy_cutoff)
    ax1.set_title(r"FES: $Rg$ vs. $\sum R_{bar}$", fontsize=14, pad=10)
    ax1.set_xlabel(r"Radius of Gyration, $Rg$ ($\mathrm{nm}$)", fontsize=12)
    ax1.set_ylabel(r"Sum of Mean Resultant Length, $\sum R_{bar}$", fontsize=12)
    fig.colorbar(c1, ax=ax1, label=r"Free Energy $\Delta G$ ($\mathrm{kcal/mol}$)")
    
    # --- PLOT 2: Rg vs Sum Writhe ---
    print("Generating FES: Rg vs Sum(|Wr|)...")
    c2 = plot_fes_axis(ax2, rg, sum_wr, bins=65, sigma=1.2, temp=temperature, vmax=energy_cutoff)
    ax2.set_title(r"FES: $Rg$ vs. $\sum |Wr_{L=1}|$", fontsize=14, pad=10)
    ax2.set_xlabel(r"Radius of Gyration, $Rg$ ($\mathrm{nm}$)", fontsize=12)
    ax2.set_ylabel(r"Sum of Absolute Writhe, $\sum |Wr|$", fontsize=12)
    fig.colorbar(c2, ax=ax2, label=r"Free Energy $\Delta G$ ($\mathrm{kcal/mol}$)")
    
    # --- PLOT r3:  vs Sum Writhe ---
    print("Generating FES: Sum(|Wr|) vs Sum Rbar...")
    c3 = plot_fes_axis(ax3, sum_wr, sum_rbar, bins=65, sigma=1.2, temp=temperature, vmax=energy_cutoff)
    ax3.set_title(r"FES: $\sum |Wr_{L=1}$| vs. $\sum R_{bar}$", fontsize=14, pad=10)
    ax3.set_ylabel(r"Sum of Mean resultant length, $\sum R_{bar}$", fontsize=12)
    ax3.set_xlabel(r"Sum of Absolute Writhe, $\sum |Wr|$", fontsize=12)
    fig.colorbar(c3, ax=ax3, label=r"Free Energy $\Delta G$ ($\mathrm{kcal/mol}$)")

    # Global visual adjustments
    plt.tight_layout()
    
    # Save image
    output_img = "FES_combined_projections.png"
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    print(f"Success! FES plots saved to '{output_img}'")
    plt.show()

if __name__ == "__main__":
    main()
