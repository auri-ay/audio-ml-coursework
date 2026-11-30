const groundTruthAudioPlayer = document.getElementById("ground-truth-audio-player");
const AAudioPlayer = document.getElementById("a-audio-player");
const BAudioPlayer = document.getElementById("b-audio-player");
const nextButton = document.getElementById("next-button");
const backButton = document.getElementById("back-button");
const testLabelCounter = document.getElementById("test-count-label")

let page = 0;
let username = window.prompt("Username");

for (r of document.querySelectorAll('input[name="sample"]')) {
    r.onclick = () => {
        send(page)
    }
}
backButton.onclick = () => {
    nextButton.disabled = false;

    page = page - 1;
    testLabelCounter.value = page+1;
    get(page);

    if (page === 0) {
        backButton.disabled = true;
    }
}

nextButton.onclick = () => {
    backButton.disabled = false

    page = page + 1;
    testLabelCounter.value = page+1;
    get(page);

    if (page === 49) {
        nextButton.disabled = true
    }
}

function get(page) {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/getAB");
    xhr.setRequestHeader('Content-Type', 'application/json');
    xhr.send(JSON.stringify({
        username: username,
        page: page
    }))
    xhr.onreadystatechange = () => {
        if (xhr.readyState !== 4) return;
        if (xhr.status === 200) {
            const data = JSON.parse(xhr.responseText);
            console.log(data)
            groundTruthAudioPlayer.src = data["groundTruthIsA"] ? data["a"] : data["b"]
            AAudioPlayer.src = data["a"]
            BAudioPlayer.src = data["b"]
            for (i of document.querySelectorAll('input[name="sample"]')) {
                i.checked = false
                if (i.value === data["selected"]) {
                    i.checked = true
                }
            }
        } else {
            alert(`Server responded with ${xhr.status} while requesting for ab testing data`)
            location.reload()
        }
    }
}

function send(page) {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/setAB");
    xhr.setRequestHeader('Content-Type', 'application/json');
    xhr.send(JSON.stringify({
        username: username,
        page: page,
        selected: document.querySelector('input[name="sample"]:checked').value
    }))
    xhr.onreadystatechange = () => {
        if (xhr.readyState !== 4) return;
        if (xhr.status === 200) {

        } else {
            alert(`Server responded with ${xhr.status} while updating selected sample`)
        }
    }
}

get(page)