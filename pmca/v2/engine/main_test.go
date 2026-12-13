package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestSchedule(t *testing.T) {
	var running, peak, judges, judgePeak, requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Messages []map[string]string
			Max      int `json:"max_tokens"`
		}
		if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
			t.Error(err)
			return
		}
		n := running.Add(1)
		defer running.Add(-1)
		for old := peak.Load(); old < n; old = peak.Load() {
			if peak.CompareAndSwap(old, n) {
				break
			}
		}
		v := fmt.Sprint(requests.Add(1))
		if in.Max == 64 {
			v = "A"
			m := judges.Add(1)
			defer judges.Add(-1)
			if m > judgePeak.Load() {
				judgePeak.Store(m)
			}
		}
		time.Sleep(20 * time.Millisecond)
		fmt.Fprintf(w, "{\"choices\":[{\"message\":{\"content\":%q},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":2}}", v)
	}))
	defer server.Close()
	old := endpoint
	endpoint = server.URL
	defer func() { endpoint = old }()
	tasks := make([]Task, 12)
	count := 0
	run(tasks, 8, func(r Result) {
		count++
		if r.Judge == nil || r.Error != "" || r.Value != r.Options[0] {
			t.Fatal("bad selection")
		}
	})
	if count != 12 || requests.Load() != 48 || peak.Load() != 8 || judgePeak.Load() != 1 {
		t.Fatal(count, requests.Load(), peak.Load(), judgePeak.Load())
	}
}
func TestNoJudge(t *testing.T) {
	a := Call{Value: "yes"}
	if r := decide(Task{}, []Call{a, a, a}); r.Judge != nil || r.Value != "yes" {
		t.Fatal(r)
	}
	if r := decide(Task{}, []Call{{Error: "length"}}); r.Judge != nil || r.Error == "" {
		t.Fatal(r)
	}
}

func TestNoModelForMalformedFunction(t *testing.T) {
	t.Setenv("PMCA_ALLOW_TESTS", "1")
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 missing")
	}
	t.Setenv("PMCA_CHECK_PYTHON", python)
	t.Setenv("PMCA_CHECK_SCRIPT", "../verify.py")
	task := Task{Kind: "code", Language: "Python", Runtime: "python", Check: "test"}
	result := decide(task, []Call{{Value: "def broken(:"}})
	if result.Value != "" || result.Error != "no candidate passed checks" || result.Verification.Mode != "syntax" {
		t.Fatal(result)
	}
}

func TestGeneratedCasesFilterBeforeJudge(t *testing.T) {
	if os.Getenv("PMCA_ALLOW_TESTS") != "1" {
		t.Skip("requires sandbox")
	}
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("PMCA_CHECK_PYTHON", python)
	t.Setenv("PMCA_CHECK_SCRIPT", "../verify.py")
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		requests.Add(1)
		var body struct{ Messages []map[string]string }
		if json.NewDecoder(req.Body).Decode(&body) != nil || len(body.Messages) != 2 || strings.Contains(body.Messages[1]["content"], "return") {
			t.Error("unexpected test prompt")
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"content":"{\"function\":\"twice\",\"cases\":[{\"args\":[4],\"expected\":8}]}"},"finish_reason":"stop"}],"usage":{"completion_tokens":20}}`)
	}))
	defer server.Close()
	old := endpoint
	endpoint = server.URL
	defer func() { endpoint = old }()
	task := Task{Kind: "code", Language: "Python", Runtime: "python", Check: "test", Q: "Write function twice(x)"}
	good := Call{Value: "def twice(x): return 2*x"}
	result := decide(task, []Call{{Value: "def twice("}, good, {Value: "def twice(x): return x+2"}})
	if result.Value != good.Value || result.Judge != nil || result.Verification.Checked != 3 || result.Verification.Passed != 1 || requests.Load() != 1 {
		t.Fatal(result)
	}
}

func TestCheckBeforeSelection(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("Python unavailable")
	}
	t.Setenv("PMCA_CHECK_PYTHON", python)
	t.Setenv("PMCA_CHECK_SCRIPT", "../verify.py")
	task := Task{Kind: "code", Language: "JSON", Runtime: "json", Check: "syntax"}
	bad, good := Call{Value: "invalid"}, Call{Value: "{}"}
	r := decide(task, []Call{bad, bad, good})
	if r.Error != "" || r.Value != "{}" || r.Vote != "{}" || r.Judge != nil || r.Verification.Checked != 2 || r.Verification.Passed != 1 {
		t.Fatal(r)
	}
	if r := decide(task, []Call{bad, bad}); r.Error == "" || r.Value != "" || r.Judge != nil {
		t.Fatal(r)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var body struct{ Messages []map[string]string }
		if err := json.NewDecoder(req.Body).Decode(&body); err != nil || len(body.Messages) != 2 {
			t.Error("bad request")
			return
		}
		if strings.Contains(body.Messages[1]["content"], bad.Value) {
			t.Error("rejected answer sent to judge")
		}
		fmt.Fprint(w, `{"choices":[{"message":{"content":"A"},"finish_reason":"stop"}],"usage":{"completion_tokens":1}}`)
	}))
	defer server.Close()
	old := endpoint
	endpoint = server.URL
	defer func() { endpoint = old }()
	r = decide(task, []Call{bad, good, {Value: "[]"}})
	if r.Error != "" || len(r.Options) != 2 || r.Judge == nil || r.Value != r.Options[0] {
		t.Fatal(r)
	}
	t.Setenv("PMCA_CHECK_SCRIPT", "missing.py")
	if r := decide(task, []Call{good}); r.Error == "" || r.Value != "" {
		t.Fatal(r)
	}
}

func TestModelAliases(t *testing.T) {
	for _, listed := range []bool{false, true} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/status" {
				fmt.Fprint(w, `{"ready":true,"memory_plan":{"budget":{"concurrent_requests":8}}}`)
				return
			}
			second := "unknown"
			if listed {
				second = model
			}
			fmt.Fprintf(w, `{"data":[{"id":"other"},{"id":%q}]}`, second)
		}))
		old := endpoint
		endpoint = server.URL
		_, err := capacity()
		endpoint = old
		server.Close()
		if (err == nil) != listed {
			t.Fatal(listed, err)
		}
	}
}

func TestLanguageContext(t *testing.T) {
	task := Task{Kind: "code", Language: "C++20", Q: "説明して: vector<int> && x"}
	for i := range roles {
		sys, q := task.solver(i)
		if !strings.Contains(sys, "dialect") || !strings.HasSuffix(q, task.Q) || !strings.Contains(q, task.Language) {
			t.Fatal(sys, q)
		}
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Messages []map[string]string }
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body.Messages) != 2 {
			t.Error("invalid judge request")
			return
		}
		prompt := body.Messages[1]["content"]
		if !strings.Contains(prompt, task.Q) || !strings.Contains(prompt, task.Language) {
			t.Error(prompt)
		}
		fmt.Fprint(w, `{"choices":[{"message":{"content":"(ｂ)"},"finish_reason":"stop"}],"usage":{"completion_tokens":3}}`)
	}))
	defer server.Close()
	old := endpoint
	endpoint = server.URL
	defer func() { endpoint = old }()
	got := judgeOrdered(task, Result{Options: []string{"first", "second"}})
	if got.Value != "second" || got.RetryFrom != nil || got.Error != "" {
		t.Fatal(got)
	}
	for _, invalid := range []string{"A or B", "AB", "A. because"} {
		if len(choice(invalid)) == 1 {
			t.Fatal(invalid)
		}
	}
}
