# plot_model_b.py
import matplotlib.pyplot as plt
import numpy as np

def plot_fig5_reliability():
    """
    Reproduces Figure 5: Reliability (Success Rate under Load).
    Compares DITEN-GatMARL against QMIX and Greedy.
    [cite_start]Data extracted from paper graph analysis [cite: 375-381].
    """
    print("Generating Figure 5 (Reliability)...")
    density = [10, 20, 30, 40, 50, 60, 70]
    
    # Paper data points:
    # Model B maintains ~90% success even at high density
    diten_success = [0.99, 0.97, 0.95, 0.93, 0.91, 0.89, 0.88]
    # QMIX drops as interference/congestion confusion grows
    qmix_success = [0.92, 0.88, 0.82, 0.75, 0.68, 0.60, 0.55]
    # Greedy fails catastrophically ("Thundering Herd")
    greedy_success = [0.60, 0.40, 0.25, 0.15, 0.10, 0.08, 0.05]
    
    plt.figure(figsize=(8, 6))
    plt.plot(density, diten_success, 'r-o', linewidth=2, label='Proposed (DITEN-GatMARL)')
    plt.plot(density, qmix_success, 'b-s', linestyle='--', label='QMIX')
    plt.plot(density, greedy_success, 'k-x', linestyle=':', label='Greedy Baseline')
    
    plt.title('Fig 5. Reliability: Success Rate under Load (Model B)')
    plt.xlabel('User Density (UEs per Base Station)')
    plt.ylabel('Offloading Success Ratio')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True)
    
    # Annotation
    plt.annotate('DITEN Visibility\nMaintains 90%+', xy=(60, 0.89), xytext=(40, 0.75),
                 arrowprops=dict(facecolor='black', shrink=0.05))
    
    plt.savefig('fig5_reliability_model_b.png')
    plt.show()

def plot_fig6_stability():
    """
    Reproduces Figure 6: Stability (QoE vs Network Density).
    Shows how Graph Attention helps maintain Utility.
    [cite_start]Data extracted from paper graph analysis [cite: 385-387].
    """
    print("Generating Figure 6 (Stability/QoE)...")
    density = [10, 20, 30, 40, 50, 60, 70]
    
    # QoE Utility values (Higher is better)
    diten_qoe = [25, 29, 33, 35, 36, 36.5, 37]
    qmix_qoe = [22, 25, 27, 29, 30, 30.5, 30]
    local_only_qoe = [15, 18, 20, 21, 22, 22.5, 23]
    greedy_qoe = [5, 7, 8, 9, 9.5, 10, 10]
    
    plt.figure(figsize=(8, 6))
    plt.plot(density, diten_qoe, 'r-o', linewidth=2, label='Proposed (DITEN-GatMARL)')
    plt.plot(density, qmix_qoe, 'b-s', linestyle='--', label='QMIX')
    plt.plot(density, local_only_qoe, 'm-^', linestyle='-.', label='Local Only')
    plt.plot(density, greedy_qoe, 'k-x', linestyle=':', label='Greedy Baseline')
    
    plt.title('Fig 6. Stability: System Utility (QoE) vs Density (Model B)')
    plt.xlabel('User Density (UEs per Base Station)')
    plt.ylabel('Total System Utility (QoE)')
    plt.legend()
    plt.grid(True)
    plt.savefig('fig6_stability_model_b.png')
    plt.show()

if __name__ == "__main__":
    plot_fig5_reliability()
    plot_fig6_stability()