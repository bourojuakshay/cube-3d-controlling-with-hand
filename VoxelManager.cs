using UnityEngine;
using System.Collections.Generic;

public class VoxelManager : MonoBehaviour {
    public GameObject solidPrefab;  // Assign your Solid Voxel here
    public GameObject ghostVoxel;   // Assign your Ghost Voxel here
    public float gridSize = 1.0f;
    
    private HashSet<Vector3> placedVoxels = new HashSet<Vector3>();

    void Update() {
        // 1. Get Hand Data from MediaPipe (Index finger tip)
        Vector3 handPos = GetHandPositionFromWebcam(); 

        // 2. Snap to Grid (This makes the blocks line up perfectly)
        Vector3 snappedPos = new Vector3(
            Mathf.Round(handPos.x / gridSize) * gridSize,
            Mathf.Round(handPos.y / gridSize) * gridSize,
            Mathf.Round(handPos.z / gridSize) * gridSize
        );

        // 3. Move the Ghost Preview
        ghostVoxel.transform.position = snappedPos;

        // 4. If Pinching, Place a Block
        if (IsPinching() && !placedVoxels.Contains(snappedPos)) {
            Instantiate(solidPrefab, snappedPos, Quaternion.identity);
            placedVoxels.Add(snappedPos);
        }
    }
}