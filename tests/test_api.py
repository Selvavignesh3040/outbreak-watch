from fastapi.testclient import TestClient

from outbreak import api, data, train

client = TestClient(api.app)


def prepare():
    data.build_features()
    model, metrics = train.train(train.load_features(), train_end="2020-12-31", valid_end="2021-03-31")
    train.save(model, metrics)
    api.reset()


def test_predict_before_training_says_what_to_do(workspace):
    r = client.post("/predict", json={"country": "Country 0"})
    assert r.status_code == 503 and "outbreak build" in r.json()["detail"]


def test_predict_returns_a_probability(workspace):
    prepare()
    r = client.post("/predict", json={"country": "country 0"})  # case does not matter
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["surge_probability"] <= 1
    assert isinstance(body["alert"], bool)
    assert "not a public-health forecast" in body["note"].lower()


def test_predict_for_a_specific_date(workspace):
    prepare()
    scored = train.load_features()
    day = str(scored[scored["location"] == "Country 1"]["date"].iloc[100].date())
    r = client.post("/predict", json={"country": "Country 1", "date": day})
    assert r.status_code == 200 and r.json()["date"] == day


def test_unknown_country_and_bad_date_give_404(workspace):
    prepare()
    assert client.post("/predict", json={"country": "Atlantis"}).status_code == 404
    assert client.post("/predict", json={"country": "Country 0", "date": "1999-01-01"}).status_code == 404


def test_countries_endpoint_lists_scored_countries(workspace):
    prepare()
    names = client.get("/countries").json()
    assert "Country 0" in names and "World" not in names
