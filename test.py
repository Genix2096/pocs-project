import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc
import time

# --- 1. Simulation Parameters ---
ebno_db_range = np.arange(0, 21, 2)  # Eb/N0 range in dB (0 to 20 dB)
ebno_db_range_rayleigh = np.arange(0, 37, 3) # Fading needs more SNR (0 to 36 dB)
N_bits = int(1e6)                    # Number of bits to simulate per point
min_errors = 100                     # Minimum number of errors to count
MODULATIONS = ['BPSK', 'QPSK', '16-QAM'] # Modulations to simulate

# --- 2. Constellation and Mapping Definitions (Normalized for Es=1) ---

def get_constellation(mod):
    """Returns constellation map, points, k, and inv_map for a modulation"""
    if mod == 'BPSK':
        k = 1
        constellation_map = {0: -1.0, 1: 1.0}
        const_points = np.array(list(constellation_map.values()))
    
    elif mod == 'QPSK':
        k = 2
        norm = 1.0 / np.sqrt(2.0)
        constellation_map = {
            (0, 0): norm * (-1 - 1j), (0, 1): norm * (-1 + 1j),
            (1, 1): norm * ( 1 + 1j), (1, 0): norm * ( 1 - 1j)
        }
        const_points = np.array(list(constellation_map.values()))

    elif mod == '16-QAM':
        k = 4
        norm = 1.0 / np.sqrt(10.0)
        bit_map_pam = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
        constellation_map = {}
        for b1, b2 in bit_map_pam.keys():
            for b3, b4 in bit_map_pam.keys():
                i_val = bit_map_pam[(b1, b2)]
                q_val = bit_map_pam[(b3, b4)]
                constellation_map[(b1, b2, b3, b4)] = norm * (i_val + 1j * q_val)
        const_points = np.array(list(constellation_map.values()))
    else:
        raise ValueError(f"Unknown modulation: {mod}")
        
    inv_map = {v: k for k, v in constellation_map.items()}
    return constellation_map, const_points, k, inv_map

# --- 3. Theoretical BER Functions ---
def q_func(x):
    return 0.5 * erfc(x / np.sqrt(2))

def theoretical_ber_awgn(ebno_db, mod):
    ebno_linear = 10**(ebno_db / 10.0)
    if mod == 'BPSK' or mod == 'QPSK':
        return q_func(np.sqrt(2 * ebno_linear))
    elif mod == '16-QAM':
        return (3.0 / 4.0) * q_func(np.sqrt((4.0 / 5.0) * ebno_linear))

# --- 4. Helper Functions (Demodulation & Simulation) ---
def find_closest_symbol(rx_symbol, const_points):
    return const_points[np.argmin(np.abs(rx_symbol - const_points))]

def run_simulation(mod, ebno_db_range, channel_type):
    """Runs the main BER simulation loop for a given mod and channel"""
    
    print(f"\nSimulating {mod} on {channel_type} channel...")
    constellation_map, const_points, k, inv_map = get_constellation(mod)
    ber_simulated = []

    for ebno_db in ebno_db_range:
        start_time = time.time()
        total_bits = 0
        total_errors = 0
        
        ebno_linear = 10**(ebno_db / 10.0)
        sigma = np.sqrt(1.0 / (2.0 * k * ebno_linear))
        
        print(f"  Running Eb/N0 = {ebno_db:2} dB", end="")
        
        while total_errors < min_errors and total_bits < (N_bits * 5): # Safety cap
            # --- Generate Source Data ---
            tx_bits = np.random.randint(0, 2, N_bits)
            
            # --- Modulation ---
            if k == 1:
                tx_symbols = np.array([constellation_map[b] for b in tx_bits])
            else:
                tx_bits_grouped = tx_bits.reshape((-1, k))
                tx_symbols = np.array([constellation_map[tuple(b)] for b in tx_bits_grouped])
            
            N_symbols = len(tx_symbols)
            
            # --- Channel Modeling (AWGN or Rayleigh) ---
            noise = np.random.normal(0, sigma, N_symbols) + \
                    1j * np.random.normal(0, sigma, N_symbols)
            
            if channel_type == 'AWGN':
                rx_symbols = tx_symbols + noise
                rx_for_demod = rx_symbols
            
            elif channel_type == 'Rayleigh':
                # Generate Rayleigh fading coefficients
                h = (np.random.normal(0, 1, N_symbols) + 1j * np.random.normal(0, 1, N_symbols)) / np.sqrt(2)
                rx_symbols = (h * tx_symbols) + noise
                # Perfect channel equalization at receiver
                rx_for_demod = rx_symbols / h
            
            # --- Demodulation & De-mapping ---
            detected_symbols = np.array([find_closest_symbol(s, const_points) for s in rx_for_demod])
            
            if k == 1:
                rx_bits = np.array([inv_map[s] for s in detected_symbols])
            else:
                rx_bit_groups = np.array([inv_map[s] for s in detected_symbols])
                rx_bits = rx_bit_groups.flatten()
            
            # --- Error Counting ---
            errors = np.sum(tx_bits != rx_bits)
            total_errors += errors
            total_bits += len(tx_bits)
            print(".", end="", flush=True) # Progress
            
        ber = total_errors / total_bits
        ber_simulated.append(ber)
        t_elapsed = time.time() - start_time
        print(f" BER: {ber:.2e} (Errors: {total_errors:5}, Bits: {total_bits:8} in {t_elapsed:.1f}s)")

    return ber_simulated

# --- 5. Plotting Function: Constellations ---
def plot_constellations(ebno_db=12.0):
    """Generates and saves a scatter plot of noisy constellations"""
    print(f"\nGenerating constellation plots for Eb/N0 = {ebno_db} dB...")
    N_symbols_plot = 1000
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # --- QPSK Plot ---
    mod = 'QPSK'
    constellation_map, const_points, k, _ = get_constellation(mod)
    ebno_linear = 10**(ebno_db / 10.0)
    sigma = np.sqrt(1.0 / (2.0 * k * ebno_linear))
    
    tx_bits = np.random.randint(0, 2, N_symbols_plot * k)
    tx_bits_grouped = tx_bits.reshape((-1, k))
    tx_symbols = np.array([constellation_map[tuple(b)] for b in tx_bits_grouped])
    
    noise = np.random.normal(0, sigma, N_symbols_plot) + 1j * np.random.normal(0, sigma, N_symbols_plot)
    rx_symbols = tx_symbols + noise
    
    ax1.scatter(np.real(rx_symbols), np.imag(rx_symbols), alpha=0.3, label='Received')
    ax1.scatter(np.real(const_points), np.imag(const_points), c='red', s=100, marker='X', label='Ideal')
    ax1.set_title(f'QPSK Constellation ($E_b/N_0 = {ebno_db}$ dB)', fontsize=16)
    ax1.grid(True)
    ax1.legend()
    ax1.set_xlabel('In-Phase (I)')
    ax1.set_ylabel('Quadrature (Q)')
    ax1.set_aspect('equal')

    # --- 16-QAM Plot ---
    mod = '16-QAM'
    constellation_map, const_points, k, _ = get_constellation(mod)
    ebno_linear = 10**(ebno_db / 10.0)
    sigma = np.sqrt(1.0 / (2.0 * k * ebno_linear))
    
    tx_bits = np.random.randint(0, 2, N_symbols_plot * k)
    tx_bits_grouped = tx_bits.reshape((-1, k))
    tx_symbols = np.array([constellation_map[tuple(b)] for b in tx_bits_grouped])
    
    noise = np.random.normal(0, sigma, N_symbols_plot) + 1j * np.random.normal(0, sigma, N_symbols_plot)
    rx_symbols = tx_symbols + noise
    
    ax2.scatter(np.real(rx_symbols), np.imag(rx_symbols), alpha=0.3)
    ax2.scatter(np.real(const_points), np.imag(const_points), c='red', s=100, marker='X')
    ax2.set_title(f'16-QAM Constellation ($E_b/N_0 = {ebno_db}$ dB)', fontsize=16)
    ax2.grid(True)
    ax2.set_xlabel('In-Phase (I)')
    ax2.set_ylabel('Quadrature (Q)')
    ax2.set_aspect('equal')
    
    fig.suptitle(f'Constellation Diagrams at $E_b/N_0 = {ebno_db}$ dB', fontsize=20, y=1.02)
    plt.tight_layout()
    plt.savefig('constellation_plots.png')
    print("Saved 'constellation_plots.png'")


# --- 6. Main Execution ---
if __name__ == "__main__":
    
    # --- Plot 1: AWGN Simulation ---
    plt.figure(figsize=(12, 8))
    ber_results_awgn = {}
    for mod in MODULATIONS:
        ber_results_awgn[mod] = run_simulation(mod, ebno_db_range, 'AWGN')
        
        # Plot Theoretical
        ber_theory = theoretical_ber_awgn(ebno_db_range, mod)
        plt.semilogy(ebno_db_range, ber_theory, label=f'{mod} (Theoretical)', linestyle='--')
        
        # Plot Simulated
        plt.semilogy(ebno_db_range, ber_results_awgn[mod], label=f'{mod} (Simulated)', marker='o', markersize=8, linestyle='')
    
    plt.title('BER vs. $E_b/N_0$ on AWGN Channel', fontsize=16)
    plt.xlabel('$E_b/N_0$ (dB)', fontsize=14)
    plt.ylabel('Bit Error Rate (BER)', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, which="both", ls="--")
    plt.ylim([1e-7, 1e0])
    plt.xlim([ebno_db_range[0], ebno_db_range[-1]])
    plt.tight_layout()
    plt.savefig('ber_vs_ebno_awgn.png')
    print("\nSaved 'ber_vs_ebno_awgn.png'")

    # --- Plot 2: Rayleigh Fading Simulation ---
    plt.figure(figsize=(12, 8))
    ber_results_rayleigh = {}
    for mod in MODULATIONS:
        ber_results_rayleigh[mod] = run_simulation(mod, ebno_db_range_rayleigh, 'Rayleigh')
        # Note: Theoretical Rayleigh curves are more complex, so we'll just plot simulated
        plt.semilogy(ebno_db_range_rayleigh, ber_results_rayleigh[mod], label=f'{mod} (Simulated)', marker='o', markersize=8)

    plt.title('BER vs. $E_b/N_0$ on Rayleigh Fading Channel', fontsize=16)
    plt.xlabel('$E_b/N_0$ (dB)', fontsize=14)
    plt.ylabel('Bit Error Rate (BER)', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, which="both", ls="--")
    plt.ylim([1e-5, 1e0])
    plt.xlim([ebno_db_range_rayleigh[0], ebno_db_range_rayleigh[-1]])
    plt.tight_layout()
    plt.savefig('ber_vs_ebno_rayleigh.png')
    print("\nSaved 'ber_vs_ebno_rayleigh.png'")
    
    # --- Plot 3: Constellation Diagrams ---
    plot_constellations(ebno_db=12.0)

    print("\n--- All Simulations Complete ---")
    print("Generated 3 files:")
    print("1. ber_vs_ebno_awgn.png (AWGN BER Plot)")
    print("2. ber_vs_ebno_rayleigh.png (Rayleigh BER Plot)")
    print("3. constellation_plots.png (Constellation Plot)")
    
    # plt.show() # Uncomment to display plots interactively