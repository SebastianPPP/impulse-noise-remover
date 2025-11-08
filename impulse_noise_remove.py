import numpy as np
import wave
import struct
import matplotlib.pyplot as plt


class ImpulseNoiseRemover:    
    def __init__(self, r=4, lambda_param=0.995, threshold=3.0, max_burst=4):
        self.r = r
        self.lambda_param = lambda_param
        self.threshold = threshold
        self.max_burst = max_burst
        
    def ewls_ar(self, y):
        N = len(y)
        y_clean = y.copy()
        
        P = np.eye(self.r) * 1000
        theta = np.zeros(self.r)
        sigma = 0.01
        
        detected_indices = []
        params_history = np.zeros((N, self.r))
        sigma_history = np.zeros(N)
        prediction_history = np.zeros(N)
        
        # Algorytm EWLS
        for k in range(self.r, N):
            phi = np.array([y_clean[k-i] for i in range(1, self.r+1)])
            y_pred = np.dot(theta, phi)
            error = y[k] - y_pred
            
            prediction_history[k] = y_pred
            sigma_history[k] = sigma
            
            if abs(error) > self.threshold * sigma:
                detected_indices.append(k)
            else:
                K = P @ phi / (self.lambda_param + phi.T @ P @ phi)
                theta = theta + K * error
                P = (P - np.outer(K, phi.T @ P)) / self.lambda_param
                sigma = np.sqrt(self.lambda_param * sigma**2 + (1 - self.lambda_param) * error**2)
            
            params_history[k] = theta
        
        # Interpolacja wykrytych zakłóceń
        if detected_indices:
            bursts = self._group_into_bursts(detected_indices)
            for burst in bursts:
                if len(burst) <= self.max_burst:
                    self._linear_interpolation(y_clean, burst)
                else:
                    for i in range(0, len(burst), self.max_burst):
                        sub_burst = burst[i:min(i+self.max_burst, len(burst))]
                        self._linear_interpolation(y_clean, sub_burst)
        
        return y_clean, detected_indices, params_history, sigma_history, prediction_history
    
    def _group_into_bursts(self, indices):
        # Grupowanie zakłóceń w serie
        if not indices:
            return []
        bursts = []
        current_burst = [indices[0]]
        for i in range(1, len(indices)):
            if indices[i] == indices[i-1] + 1:
                current_burst.append(indices[i])
            else:
                bursts.append(current_burst)
                current_burst = [indices[i]]
        bursts.append(current_burst)
        return bursts
    
    def _linear_interpolation(self, signal, burst_indices):
        # Interpolacja liniowa dla serii 
        if not burst_indices:
            return
        start_idx = burst_indices[0]
        end_idx = burst_indices[-1]
        before_idx = max(0, start_idx - 1)
        after_idx = min(len(signal) - 1, end_idx + 1)
        y_before = signal[before_idx]
        y_after = signal[after_idx]
        n_samples = len(burst_indices)
        for i, idx in enumerate(burst_indices):
            alpha = (i + 1) / (n_samples + 1)
            signal[idx] = (1 - alpha) * y_before + alpha * y_after


def read_wav(filename):
    with wave.open(filename, 'rb') as wav_file:
        n_channels = wav_file.getnchannels()
        sampwidth = wav_file.getsampwidth()
        framerate = wav_file.getframerate()
        n_frames = wav_file.getnframes()
        frames = wav_file.readframes(n_frames)
        
        if sampwidth == 2:
            data = np.array(struct.unpack(f'{n_frames * n_channels}h', frames))
        else:
            raise ValueError(f"Nieobsługiwana szerokość próbki: {sampwidth}")
        
        return data, framerate, sampwidth, n_channels


def write_wav(filename, data, framerate, sampwidth=2, n_channels=1):
    with wave.open(filename, 'wb') as wav_file:
        wav_file.setnchannels(n_channels)
        wav_file.setsampwidth(sampwidth)
        wav_file.setframerate(framerate)
        data_int = np.clip(data, -32768, 32767).astype(np.int16)
        wav_file.writeframes(data_int.tobytes())


def plot_results(original_data, cleaned_data, detected_indices, sigma_history, 
                 prediction_history, params_history, framerate, threshold, 
                 start_sec=5.0, duration_sec=2.0):
    # Wybór fragmentu
    start_sample = int(start_sec * framerate)
    end_sample = int((start_sec + duration_sec) * framerate)
    
    original_fragment = original_data[start_sample:end_sample]
    cleaned_fragment = cleaned_data[start_sample:end_sample]
    sigma_fragment = sigma_history[start_sample:end_sample]
    prediction_fragment = prediction_history[start_sample:end_sample]
    params_fragment = params_history[start_sample:end_sample]
    
    time = np.arange(len(original_fragment)) / framerate + start_sec

    detected_in_fragment = [i - start_sample for i in detected_indices 
                           if start_sample <= i < end_sample]
    
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    
    # Sygnał oryginalny z zakłóceniami
    axes[0].plot(time, original_fragment, 'b-', linewidth=0.5, alpha=0.7)
    if detected_in_fragment:
        axes[0].scatter(time[detected_in_fragment], 
                       original_fragment[detected_in_fragment],
                       c='red', s=30, marker='x', label=f'Zakłócenia ({len(detected_in_fragment)})')
    axes[0].set_ylabel('Amplituda')
    axes[0].set_title('Sygnał oryginalny z zakłóceniami')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    
    # Sygnał oczyszczony
    axes[1].plot(time, cleaned_fragment, 'g-', linewidth=0.5)
    axes[1].set_ylabel('Amplituda')
    axes[1].set_title('Sygnał po usunięciu zakłóceń')
    axes[1].grid(True, alpha=0.3)
    
    # Różnica (usunięte zakłócenia)
    diff = original_fragment - cleaned_fragment
    axes[2].plot(time, diff, 'r-', linewidth=0.5)
    axes[2].set_ylabel('Amplituda')
    axes[2].set_title('Usunięte zakłócenia (różnica)')
    axes[2].grid(True, alpha=0.3)
    
    # Parametry AR
    for i in range(params_fragment.shape[1]):
        axes[3].plot(time, params_fragment[:, i], label=f'a{i+1}', linewidth=1)
    axes[3].set_xlabel('Czas [s]')
    axes[3].set_ylabel('Wartość')
    axes[3].set_title('Ewolucja parametrów modelu AR')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def main():
    print("=" * 70)
    print("USUWANIE ZAKŁÓCEŃ IMPULSOWYCH Z PLIKU WAV")
    print("=" * 70)
    print()
    
    # Pobieranie parametrów z konsoli
    input_file = input("Podaj ścieżkę do pliku wejściowego WAV: ").strip()
    output_file = input("Podaj ścieżkę do pliku wyjściowego WAV: ").strip()
    
    print("\nParametry algorytmu:")
    r = int(input("Rząd AR (r, domyślnie 4): ") or "4")
    lambda_param = float(input("Lambda (λ): ") or "0.995")
    threshold = float(input("Próg (σ) (domyślnie 3): ") or "3.0")
    max_burst = int(input("Max seria zakłóceń: ") or "4")
    
    print("\nParametry wizualizacji:")
    start_sec = float(input("Początek rysowania wykresu [s]: ") or "5.0")
    duration_sec = float(input("Długość wykresu [s]: ") or "2.0")
    
    print("\n" + "=" * 70)
    print("PRZETWARZANIE...")
    print("=" * 70)
    
    # Wczytanie pliku
    print(f"\n[1/5] Wczytywanie pliku: {input_file}")
    data, framerate, sampwidth, n_channels = read_wav(input_file)
    print(f"Wczytano {len(data)} próbek, {framerate} Hz, {sampwidth*8}-bit, {n_channels} kanał(y)")
    
    # Normalizacja
    print("\n[2/5] Normalizacja danych...")
    original_data = data.astype(np.float64) / 32768.0
    print(f"Zakres: [{original_data.min():.3f}, {original_data.max():.3f}]")
    
    # Inicjalizacja algorytmu
    print("\n[3/5] Inicjalizacja algorytmu EWLS...")
    remover = ImpulseNoiseRemover(
        r=r,
        lambda_param=lambda_param,
        threshold=threshold,
        max_burst=max_burst
    )
    print(f"AR({r})\nλ = {lambda_param}\npróg = {threshold}σ\nmax_seria = {max_burst}")
    
    # Przetwarzanie
    print("\n[4/5] Usuwanie zakłóceń...")
    cleaned_normalized, detected_indices, params_history, sigma_history, prediction_history = remover.ewls_ar(original_data)
    cleaned_data = (cleaned_normalized * 32768.0).astype(np.int16)
    print(f"Wykryto {len(detected_indices)} zakłóceń ({100*len(detected_indices)/len(data):.3f}%)")
    
    # Zapis
    print(f"\n[5/5] Zapisywanie wyniku: {output_file}")
    write_wav(output_file, cleaned_data, framerate, sampwidth, n_channels=1)
    print(f"Plik zapisany pomyślnie")
    
    # Statystyki
    print("\n" + "=" * 70)
    print("STATYSTYKI")
    print("=" * 70)
    duration = len(data) / framerate
    print(f"Długość sygnału:      {duration:.2f} s ({len(data)} próbek)")
    print(f"Wykryte zakłócenia:   {len(detected_indices)} próbek")
    print(f"Procent zakłóceń:     {100*len(detected_indices)/len(data):.3f}%")
    
    print("\n" + "=" * 70)
    print("WIZUALIZACJA")
    print("=" * 70)
    print(f"Wyświetlanie wykresu: od {start_sec}s, długość {duration_sec}s")
    
    # Wykresy
    plot_results(original_data, cleaned_normalized, detected_indices, 
                 sigma_history, prediction_history, params_history, 
                 framerate, threshold, start_sec, duration_sec)
    
    print("\nZAKOŃCZONO POMYŚLNIE!")


if __name__ == "__main__":
    main()
