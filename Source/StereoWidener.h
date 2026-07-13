#pragma once

#include <array>

class ApfStereoWidener
{
private:
	constexpr static int MaxDelayLength = 256;
	constexpr static int n = 5;
	int m1[5] = { 42, 179, 51, 63, 65 };
	int m2[5] = { 28, 53, 228, 41, 50 };
	float k1[5] = { 0.61601698f, -0.10735027f, 0.35802880f, 0.23541275f, -0.10000000f };
	float k2[5] = { 0.59435645f, 0.45783254f, -0.29993878f, -0.10564153f, 0.16447751f };
	//float z1[6][MaxDelayLength] = { 0 };
	//float z2[6][MaxDelayLength] = { 0 };
	using DelayType = std::array<std::array<float, MaxDelayLength>, n>;
	DelayType z1{};
	DelayType z2{};
	int pos = 0;
	float wider = 1.0;

	template <int layer>//´Ón-1¿ªÊ¼
	float ProcessChain(float x, float* k, int* m, DelayType& z, float wider)
	{
		if constexpr (layer < 0) return x;
		else
		{
			float ki = k[layer] * wider;
			float a = x - z[layer][pos] * ki;
			float y = a * ki + z[layer][pos];
			int writeIdx = (pos + m[layer]) & (MaxDelayLength - 1);
			z[layer][writeIdx] = ProcessChain<layer - 1>(a, k, m, z, wider);
			return y;
		}
	}
public:
	void Reset()
	{
		for (auto& v : z1)for (auto& v2 : v)v2 = 0;
		for (auto& v : z2)for (auto& v2 : v)v2 = 0;
		pos = 0;
	}
	void ProcessBlock(const float* inl, const float* inr, float* outl, float* outr, int numSamples)
	{
		for (int i = 0; i < numSamples; ++i)
		{
			outl[i] = ProcessChain<n - 1>(inl[i], k1, m1, z1, wider);
			outr[i] = ProcessChain<n - 1>(inr[i], k2, m2, z2, wider);
			pos++;
			if (pos >= MaxDelayLength)pos = 0;
		}
	}
	void SetWider(float wider)
	{
		this->wider = wider;
	}
};