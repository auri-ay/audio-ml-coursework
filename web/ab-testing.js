const groundTruthAudioPlayer = document.getElementById("ground-truth-audio-player");
const AAudioPlayer = document.getElementById("a-audio-player");
const BAudioPlayer = document.getElementById("b-audio-player");

let page = 0;
let username = window.prompt("Username");

function get(page){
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
            groundTruthAudioPlayer.src = data["ground_truth"]
            AAudioPlayer.src = data["a"]
            BAudioPlayer.src = data["b"]
            for (i of document.querySelectorAll('input[name="sample"]')){
                if (i.value === data["selected"]){
                    i.checked = true
                }
            }
        }else{
            alert("Server responded with a non 200 response while requesting for ab testing data")
            location.reload()

        }
    }
}

function send(page){
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/sendAB");
    xhr.setRequestHeader('Content-Type', 'application/json');
    xhr.send(JSON.stringify({
        username: username,
        page: page,
        selected: document.querySelector('input[name="sample"]:checked').value
    }))
    xhr.onreadystatechange = () => {
        if (xhr.readyState !== 4) return;
        if (xhr.status === 200) {

        }else{
            alert("Server responded with a non 200 response while updating selected sample")
            location.reload()
        }
    }
}

get(0)