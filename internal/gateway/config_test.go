package gateway

import (
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func writeTempConfig(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatalf("write temp config: %v", err)
	}
	return path
}

func TestConfigManager_BootstrapAndLoad(t *testing.T) {
	t.Run("bootstraps default config when file is missing", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "missing.json")
		cm, err := NewConfigManager(path)
		if err != nil {
			t.Fatalf("NewConfigManager() error = %v", err)
		}
		if !cm.HasRoutes() {
			t.Fatal("expected HasRoutes() to be true after bootstrap")
		}
		rule, ok := cm.GetRouteRule("customer-support")
		if !ok {
			t.Fatal("expected default route 'customer-support'")
		}
		if len(rule.Primaries) != 2 || len(rule.Shadows) != 1 {
			t.Fatalf("unexpected default route shape: %+v", rule)
		}
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("expected default config file to be written: %v", err)
		}
	})

	tests := []struct {
		name    string
		json    string
		wantErr bool
	}{
		{
			name: "valid config with default and explicit providers",
			json: `{
				"support": {
					"primaries": [
						{"model": "gpt-4o", "weight": 90, "provider": "openai"},
						{"model": "gpt-4o-canary", "weight": 10}
					],
					"shadows": [{"model": "haiku-shadow", "sample_rate": 0.5}]
				}
			}`,
			wantErr: false,
		},
		{
			name:    "malformed JSON",
			json:    `{"support": {`,
			wantErr: true,
		},
		{
			name: "unsupported provider",
			json: `{
				"support": {
					"primaries": [{"model": "gpt-4o", "weight": 100, "provider": "anthropic"}]
				}
			}`,
			wantErr: true,
		},
		{
			name: "conflicting providers for same model across routes",
			json: `{
				"route-a": {"primaries": [{"model": "shared-model", "weight": 100, "provider": "openai"}]},
				"route-b": {"primaries": [{"model": "shared-model", "weight": 100, "provider": "mock"}]}
			}`,
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			path := writeTempConfig(t, tc.json)
			cm, err := NewConfigManager(path)
			if (err != nil) != tc.wantErr {
				t.Fatalf("NewConfigManager() error = %v, wantErr = %v", err, tc.wantErr)
			}
			if !tc.wantErr {
				rule, ok := cm.GetRouteRule("support")
				if !ok {
					t.Fatal("expected route 'support'")
				}
				if got := rule.Primaries[0].GetProvider(); got != "openai" {
					t.Errorf("Primaries[0].GetProvider() = %q, want %q", got, "openai")
				}
				if got := rule.Primaries[1].GetProvider(); got != "mock" {
					t.Errorf("Primaries[1].GetProvider() = %q, want %q", got, "mock")
				}
			}
		})
	}
}

func TestConfigManager_UpdateCanaryWeight(t *testing.T) {
	baseJSON := `{
		"customer-support": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 90},
				{"model": "gpt-4o-canary", "weight": 10}
			]
		}
	}`

	tests := []struct {
		name       string
		route      string
		model      string
		newWeight  int
		wantErr    bool
		wantProd   int
		wantCanary int
	}{
		{
			name:       "rollback canary to 0 restores prod to 100",
			route:      "customer-support",
			model:      "gpt-4o-canary",
			newWeight:  0,
			wantProd:   100,
			wantCanary: 0,
		},
		{
			name:       "promote canary to 100 drops prod to 0",
			route:      "customer-support",
			model:      "gpt-4o-canary",
			newWeight:  100,
			wantProd:   0,
			wantCanary: 100,
		},
		{
			name:       "intermediate weight 30 sets prod to 70",
			route:      "customer-support",
			model:      "gpt-4o-canary",
			newWeight:  30,
			wantProd:   70,
			wantCanary: 30,
		},
		{
			name:      "nonexistent route returns error",
			route:     "missing-route",
			model:     "gpt-4o-canary",
			newWeight: 0,
			wantErr:   true,
		},
		{
			name:      "nonexistent model returns error",
			route:     "customer-support",
			model:     "missing-model",
			newWeight: 0,
			wantErr:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			path := writeTempConfig(t, baseJSON)
			cm, err := NewConfigManager(path)
			if err != nil {
				t.Fatalf("NewConfigManager() error = %v", err)
			}

			err = cm.UpdateCanaryWeight(tc.route, tc.model, tc.newWeight)
			if (err != nil) != tc.wantErr {
				t.Fatalf("UpdateCanaryWeight() error = %v, wantErr = %v", err, tc.wantErr)
			}
			if tc.wantErr {
				// Failed update must leave existing weights untouched.
				rule, _ := cm.GetRouteRule("customer-support")
				if rule.Primaries[0].Weight != 90 || rule.Primaries[1].Weight != 10 {
					t.Errorf("weights mutated on failed update: (%d, %d), want (90, 10)",
						rule.Primaries[0].Weight, rule.Primaries[1].Weight)
				}
				return
			}

			// Verify both in-memory state and persisted config on disk.
			reloaded, err := NewConfigManager(path)
			if err != nil {
				t.Fatalf("reload config after UpdateCanaryWeight: %v", err)
			}
			for _, mgr := range []*ConfigManager{cm, reloaded} {
				rule, _ := mgr.GetRouteRule("customer-support")
				if rule.Primaries[0].Weight != tc.wantProd || rule.Primaries[1].Weight != tc.wantCanary {
					t.Errorf("weights = (%d, %d), want (%d, %d)",
						rule.Primaries[0].Weight, rule.Primaries[1].Weight, tc.wantProd, tc.wantCanary)
				}
			}
		})
	}
}

func TestConfigManager_SnapshotIsolationAndConcurrency(t *testing.T) {
	path := writeTempConfig(t, `{
		"customer-support": {
			"primaries": [
				{"model": "gpt-4o-prod", "weight": 90},
				{"model": "gpt-4o-canary", "weight": 10}
			],
			"shadows": [{"model": "haiku-shadow", "sample_rate": 1.0}]
		}
	}`)
	cm, err := NewConfigManager(path)
	if err != nil {
		t.Fatalf("NewConfigManager() error = %v", err)
	}

	// Mutating a returned snapshot must not affect stored state.
	snap, _ := cm.GetRouteRule("customer-support")
	snap.Primaries[0].Weight = 999
	fresh, _ := cm.GetRouteRule("customer-support")
	if fresh.Primaries[0].Weight != 90 {
		t.Fatalf("mutating snapshot leaked into ConfigManager: got %d, want 90", fresh.Primaries[0].Weight)
	}

	// Failed Load() must preserve prior in-memory config.
	if err := os.WriteFile(path, []byte(`{"bad":{"primaries":[{"model":"m","weight":100,"provider":"unknown"}]}}`), 0644); err != nil {
		t.Fatalf("overwrite config: %v", err)
	}
	if err := cm.Load(); err == nil {
		t.Fatal("expected Load() error on unsupported provider")
	}
	if _, ok := cm.GetRouteRule("customer-support"); !ok {
		t.Fatal("expected prior in-memory route to survive failed Load()")
	}
	// Restore valid config before concurrent UpdateCanaryWeight writes.
	if err := cm.Save(); err != nil {
		t.Fatalf("restore valid config: %v", err)
	}

	// Concurrent reads and weight updates must be race-free.
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				if id%4 == 0 {
					w := 10
					if j%2 == 0 {
						w = 0
					}
					_ = cm.UpdateCanaryWeight("customer-support", "gpt-4o-canary", w)
				} else {
					rule, ok := cm.GetRouteRule("customer-support")
					if !ok || len(rule.Primaries) != 2 {
						t.Errorf("unexpected GetRouteRule result: ok=%v rule=%+v", ok, rule)
					}
					_ = cm.GetAllRouteRules()
				}
			}
		}(i)
	}
	wg.Wait()
}
