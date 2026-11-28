cp -r ./data ./data-backup
muninn search --data ./data-backup --collection docs --vector-file query.json -k 1
