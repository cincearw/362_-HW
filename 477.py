import numpy as np
import matplotlib.pyplot as plt
import random


# Part 1: Analog + PCM


# make an analog sine wave
def analog_signal(freq, t):
    # sine wave with amplitude 5
    return 5 * np.sin(2 * np.pi * freq * t)

# PCM encoder: quantization and binary conversion
def pcm_encode(signal, num_bits):
    levels = 2 ** num_bits
    sig_min, sig_max = min(signal), max(signal)
    step_size = (sig_max - sig_min) / (levels - 1)

    # quantization indices
    indices = np.round((signal - sig_min) / step_size).astype(int)
    indices = np.clip(indices, 0, levels - 1)

    # quantized values
    quantized = indices * step_size + sig_min

    # binary strings
    binaries = [format(i, f'0{num_bits}b') for i in indices]

    return indices, quantized, binaries, step_size, sig_min


# parameters
freq = 5     # Hz
duration = 1 # seconds
fs = 1000    # sampling rate

# time vector
time = np.linspace(0, duration, int(fs*duration), endpoint=False)

# generate sine wave
amplitude = analog_signal(freq, time)

# encode into 4-bit and 8-bit
ind4, q4, bits4, step4, sig_min4 = pcm_encode(amplitude, 4)
ind8, q8, bits8, step8, sig_min8 = pcm_encode(amplitude, 8)

# show first 10 samples
print("=== First 10 samples (4-bit) ===")
for i in range(10):
    print("t=%.4fs, x=%.4f, index=%d, bits=%s, q=%.4f" %
          (time[i], amplitude[i], ind4[i], bits4[i], q4[i]))

print("\n=== First 10 samples (8-bit) ===")
for i in range(10):
    print("t=%.4fs, x=%.4f, index=%d, bits=%s, q=%.4f" %
          (time[i], amplitude[i], ind8[i], bits8[i], q8[i]))

# make bitstreams (first 10 samples only)
pcm_stream4 = ''.join(bits4[:10])
pcm_stream8 = ''.join(bits8[:10])
print("\n4-bit PCM stream (first 10 samples):")
print(pcm_stream4)
print("\n8-bit PCM stream (first 10 samples):")
print(pcm_stream8)

# decoding (binary back to numbers)
decoded_ind4 = np.array([int(b, 2) for b in bits4])
decoded_ind8 = np.array([int(b, 2) for b in bits8])
decoded_q4 = decoded_ind4 * step4 + sig_min4
decoded_q8 = decoded_ind8 * step8 + sig_min8

# error analysis
err4 = amplitude - decoded_q4
err8 = amplitude - decoded_q8
print("\nQuantization Errors:")
print("MSE (4-bit):", np.mean(err4**2))
print("MSE (8-bit):", np.mean(err8**2))

# plot everything
# (a) Original analog and sampled signal
plt.figure()
plt.plot(time, amplitude, label="Analog Signal")
plt.scatter(time[::50], amplitude[::50], color="red", label="Sampled Points", s=15)  # show sparse samples
plt.title("Original Analog and Sampled Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

# (b) Quantized signals (4-bit and 8-bit)
plt.figure()
plt.plot(time, amplitude, label="Original")
plt.step(time, q4, where="mid", label="4-bit Quantized", alpha=0.7)
plt.step(time, q8, where="mid", label="8-bit Quantized", alpha=0.7)
plt.title("Quantized Signals")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

# (c) Reconstructed signals (4-bit and 8-bit)
plt.figure()
plt.plot(time, decoded_q4, label="Reconstructed 4-bit")
plt.plot(time, decoded_q8, label="Reconstructed 8-bit")
plt.title("Reconstructed Signals")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

# (d) Comparison of original vs reconstructed
plt.figure()
plt.plot(time, amplitude, label="Original")
plt.plot(time, decoded_q4, label="Reconstructed 4-bit", alpha=0.7)
plt.plot(time, decoded_q8, label="Reconstructed 8-bit", alpha=0.7)
plt.title("Original vs Reconstructed Signals")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)



# Part 2: Parity Bits


# add parity to 8-bit words
def add_parity_bit(myList, parity="even"):
    newList = []
    for bits in myList:
        count1s = bits.count("1")
        if parity == "even":
            if count1s % 2 == 0:
                p = "0"
            else:
                p = "1"
        else:  # odd parity
            if count1s % 2 == 0:
                p = "1"
            else:
                p = "0"
        newList.append(bits + p)  # append parity
    return newList

# introduce random errors
def introduce_errors(cwList, numErrors=5):
    broken = cwList.copy()
    whereErrors = random.sample(range(len(cwList)), numErrors)
    for i in whereErrors:
        temp = list(broken[i])
        pos = random.randint(0, len(temp)-1)
        if temp[pos] == "0":
            temp[pos] = "1"
        else:
            temp[pos] = "0"
        broken[i] = "".join(temp)
    return broken, whereErrors

# check parity
def parity_check(cwList, parity="even"):
    results = []
    for cw in cwList:
        data = cw[:-1]
        pbit = cw[-1]
        total1s = data.count("1") + int(pbit)
        if parity == "even":
            if total1s % 2 == 0:
                status = "OK"
            else:
                status = "Error"
        else:
            if total1s % 2 == 1:
                status = "OK"
            else:
                status = "Error"
        results.append((status, data))
    return results


# use first 100 words from 8-bit PCM
first100 = bits8[:100]

# add parity bits
withParity = add_parity_bit(first100, parity="even")

# break some of them
corrupted, errorSpots = introduce_errors(withParity, numErrors=10)

# check results
checked = parity_check(corrupted, parity="even")

# print demo for first 10
print("\n=== PARITY CHECK DEMO ===")
for i in range(10):
    stat, dataword = checked[i]
    print("Index:", i)
    print(" Original:", first100[i])
    print(" With parity:", withParity[i])
    print(" Transmitted:", corrupted[i])
    print(" Status:", stat)
    print(" Dataword:", dataword)
    print("")